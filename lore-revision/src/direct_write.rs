// SPDX-FileCopyrightText: 2026 Epic Games, Inc.
// SPDX-License-Identifier: MIT
//! Cascade fork-local: metadata-free single-path staging.
//!
//! Checkpoint 3 of `docs/proposed/direct-to-store-writes.md` (cascade
//! `server` repo, §2/§5): `stage_filesystem_path`/`stage_node_from_metadata`
//! (`stage.rs`) walk a path root-to-leaf, but every component -- including
//! every ancestor directory -- is discovered by calling
//! `lore_io::IoDriver::global().metadata(...)` against a real filesystem
//! path. There is no existing entry point that builds the same tree
//! structure from caller-supplied facts instead.
//!
//! [`stage_leaf_from_facts`] is that entry point, narrowed to exactly what a
//! whole-file write needs: every ancestor is a directory (created if
//! missing, reused if present), and the leaf is a file whose content
//! address/size/mode the caller already knows (it already wrote the bytes
//! into the immutable store -- see `immutable::write`/`write_from_file`).
//! Reuses the same tree-mutation primitives `stage_node_from_metadata`
//! itself calls (`State::find_subnode`, `State::node_add`), so slot
//! allocation, sibling linking and nametable bookkeeping are exactly the
//! tested logic already relied on elsewhere -- only the source of each
//! component's facts changes.
//!
//! **Deliberately narrower than `stage_node_from_metadata`.** No case-
//! mismatch handling, no link crossing, no layers, no filters, and no
//! type-mismatch delete-and-recreate dance: a path component that already
//! exists as the wrong kind (a file where a directory is expected, or vice
//! versa) is a hard error here, not an automatic reconciliation. None of
//! those apply to a write path that always knows its own exact target path
//! and never scans a real filesystem tree; see the doc's §2 finding that
//! reusing `stage_node_from_metadata` wholesale would mean reimplementing
//! that reconciliation logic independently anyway, which this avoids simply
//! by not needing it.
//!
//! Checkpoint 4 adds three more metadata-free entry points for the same
//! reason -- [`stage_directory_from_facts`] (`create_dir`),
//! [`stage_delete_from_facts`] (`delete`) and [`stage_move_from_facts`]
//! (`rename`) -- plus one correctness fix all four now share: a path
//! component this walk finds already staged-delete must be *undeleted*
//! (its staged-delete flags cleared) rather than treated as a live
//! occupant, since an eager `delete()` immediately preceding a re-create at
//! the same path is now a mainline sequence, not a rare race. A staged-
//! delete node whose *type* doesn't match what's being staged is instead
//! left alone (its deletion stands) and a fresh node is added alongside it,
//! matching `stage_node_from_metadata`'s own type-mismatch delete-and-
//! recreate handling (`stage.rs:1614-1629`).

use std::str::FromStr;
use std::sync::Arc;

use lore_error_set::ForwardStrict;

use crate::errors::InvalidArguments;
use crate::errors::NodeNotFound;
use crate::hash;
use crate::lore::Address;
use crate::lore::Hash;
use crate::node;
use crate::node::Node;
use crate::node::NodeBlock;
use crate::node::NodeFileMetadata;
use crate::node::NodeFileMetadataBlock;
use crate::node::NodeFlags;
use crate::node::NodeID;
use crate::node::ROOT_NODE;
use crate::repository::RepositoryContext;
use crate::stage::StageError;
use crate::stage::StageStats;
use crate::state::Mark;
use crate::state::State;
use crate::state::StateError;
use crate::state::StateNodeChildrenIterator;
use crate::util::path::RelativePath;

/// A leaf file's content facts, already known to the caller because it
/// already wrote the bytes into the immutable store -- see
/// `immutable::write`/`write_from_file`.
#[derive(Debug, Clone, Copy)]
pub struct LeafContent {
    pub address: Address,
    pub size: u64,
    pub mode: u16,
}

/// What the final path component of a metadata-free walk is being staged
/// as -- an intermediate component (reached via [`stage_leaf_from_facts`]'s
/// or [`stage_directory_from_facts`]'s ancestor walk) is always a directory
/// regardless of this; this only describes the walk's own target.
#[derive(Debug, Clone, Copy)]
enum ComponentKind {
    Directory,
    File(LeafContent),
}

/// Walk `path` from the repository root, creating any missing ancestor
/// directory and creating-or-updating the leaf file, without ever touching
/// a real filesystem path. Returns the leaf's `NodeID`.
///
/// Every ancestor component must already be (or be freshly created as) a
/// directory, and the final component must already be (or be freshly
/// created as) a file; a path component of the wrong kind is rejected with
/// [`StateError::internal`] rather than reconciled automatically (see the
/// module doc).
///
/// Marks the leaf `NodeFlags::StagedAdd` (new leaf) or `NodeFlags::
/// StagedModify` (existing leaf) via `State::node_mark`, which as a side
/// effect marks every ancestor `NodeFlags::Staged` too -- the walk this
/// crate's real staging code already relies on to know which directories
/// have something staged underneath them (see `commit::rehash_staged_directory`,
/// direct-to-store-writes.md §4/§7).
pub async fn stage_leaf_from_facts(
    repository: Arc<RepositoryContext>,
    state: Arc<State>,
    path: &str,
    content: LeafContent,
) -> Result<NodeID, StateError> {
    stage_path_from_facts(repository, state, path, ComponentKind::File(content)).await
}

/// Walk `path` from the repository root, creating any missing ancestor
/// directory and creating-or-reusing the leaf itself as an empty directory
/// -- the metadata-free equivalent of `create_dir`/MKCOL. Returns the
/// leaf directory's `NodeID`.
///
/// Same reconciliation rules as [`stage_leaf_from_facts`]: every component,
/// including the leaf, must already be (or be freshly created as) a
/// directory.
pub async fn stage_directory_from_facts(
    repository: Arc<RepositoryContext>,
    state: Arc<State>,
    path: &str,
) -> Result<NodeID, StateError> {
    stage_path_from_facts(repository, state, path, ComponentKind::Directory).await
}

async fn stage_path_from_facts(
    repository: Arc<RepositoryContext>,
    state: Arc<State>,
    path: &str,
    leaf: ComponentKind,
) -> Result<NodeID, StateError> {
    let components: Vec<&str> = path.split('/').filter(|c| !c.is_empty()).collect();
    if components.is_empty() {
        return Err(StateError::from(InvalidArguments {
            reason: "cannot stage the repository root as a leaf".into(),
        }));
    }

    let mut parent = ROOT_NODE;
    let last = components.len() - 1;
    for (index, name) in components.iter().enumerate() {
        let kind = if index == last {
            leaf
        } else {
            ComponentKind::Directory
        };
        parent = stage_one_component(repository.clone(), state.clone(), parent, name, kind).await?;
    }

    Ok(parent)
}

/// Removes every staged-delete flag from `node_id`, in place -- the
/// metadata-free equivalent of `stage_node_from_metadata`'s "Undelete if
/// deleted" branch, minus the forced `StagedModify` mark that branch makes
/// instead: callers here always follow up with their own `node_mark` (a
/// leaf's, whose bubble-up already covers every ancestor this function
/// might be called for).
///
/// `at` is where the walk found the node, its parent and name hash: a
/// concurrent move or delete that took it away since is reported as
/// [`NodeNotFound`] rather than clearing a node somewhere else.
///
/// Also clears the node's file metadata. The node is reused so the file's
/// history stays continuous, but to whoever deleted the path and created it
/// again it's a new file, and a new file has no metadata (`rm x; touch x`
/// leaves `x` with no extended attributes).
async fn clear_staged_delete(
    state: &Arc<State>,
    repository: &Arc<RepositoryContext>,
    node_id: NodeID,
    at: (NodeID, u64),
) -> Result<(), StateError> {
    let block = state
        .block(repository.clone(), NodeBlock::index(node_id))
        .await?;
    if !state.node_change_in_place(&block, node_id, at, |held| {
        held.clear_staged_flags();
        true
    }) {
        return Err(NodeNotFound.into());
    }

    let metadata_node = node::node_to_file_metadata(node_id);
    let metadata_block_index = NodeFileMetadataBlock::index(metadata_node);
    if let Some(metadata_block) = state
        .try_block_file_metadata_existing(repository.clone(), metadata_block_index)
        .await?
    {
        let dirtied = {
            let mut block_writer = metadata_block.write();
            let slot = block_writer.node(NodeFileMetadata::index(metadata_node));
            if slot.metadata.is_zero() {
                false
            } else {
                slot.metadata = Hash::default();
                block_writer.mark_dirty()
            }
        };
        if dirtied {
            state.block_file_metadata_modified(metadata_block, metadata_block_index);
        }
    }
    Ok(())
}

async fn create_new_component(
    repository: Arc<RepositoryContext>,
    state: Arc<State>,
    parent: NodeID,
    name: &str,
    name_hash: u64,
    kind: ComponentKind,
) -> Result<NodeID, StateError> {
    let node = match kind {
        ComponentKind::Directory => Node {
            name_hash,
            ..Default::default()
        },
        ComponentKind::File(content) => Node {
            flags: NodeFlags::File.bits(),
            mode: content.mode,
            name_hash,
            size: content.size,
            address: content.address,
            ..Default::default()
        },
    };
    let mut node = node;
    node.set_trusted_content(matches!(kind, ComponentKind::File(_)));
    let node_id = state
        .node_add(repository.clone(), parent, node, name)
        .await?;
    let flags = match kind {
        ComponentKind::Directory => NodeFlags::Staged,
        ComponentKind::File(_) => NodeFlags::StagedAdd,
    };
    state
        .node_mark(&repository, node_id, Mark::staged(flags, true))
        .await?;
    Ok(node_id)
}

async fn stage_one_component(
    repository: Arc<RepositoryContext>,
    state: Arc<State>,
    parent: NodeID,
    name: &str,
    kind: ComponentKind,
) -> Result<NodeID, StateError> {
    let name_hash = hash::hash_string(name);

    match state
        .find_subnode(repository.clone(), parent, name_hash)
        .await
    {
        Ok(existing) => {
            let node = state.node(repository.clone(), existing).await?;
            let wants_directory = matches!(kind, ComponentKind::Directory);
            let type_matches = if wants_directory {
                node.is_directory()
            } else {
                node.is_file()
            };

            if node.is_staged_delete() {
                if !type_matches {
                    // The deleted node stays deleted; a fresh node of the
                    // right kind is added alongside it, same as
                    // `stage_node_from_metadata`'s type-mismatch handling.
                    return create_new_component(repository, state, parent, name, name_hash, kind)
                        .await;
                }
                clear_staged_delete(&state, &repository, existing, (parent, name_hash)).await?;
            } else if !type_matches {
                let expected = if wants_directory {
                    "a directory"
                } else {
                    "a file"
                };
                return Err(StateError::from(InvalidArguments {
                    reason: format!(
                        "cannot stage '{name}' as {expected}: an existing node there is not {expected}"
                    ),
                }));
            }

            if let ComponentKind::File(content) = kind {
                update_leaf(&state, &repository, existing, (parent, name_hash), content).await?;
                state
                    .node_mark(
                        &repository,
                        existing,
                        Mark::staged(NodeFlags::StagedModify, true),
                    )
                    .await?;
            }
            Ok(existing)
        }
        Err(e) if e.is_node_not_found() => {
            create_new_component(repository, state, parent, name, name_hash, kind).await
        }
        Err(e) => Err(e),
    }
}

/// Update an existing leaf's content facts in place
/// ([`NodeContent::set_content`](crate::state::NodeContent::set_content):
/// `mode`/`size`/`address`, keeping the node's own file ID where the
/// address carries none) -- plus setting the trusted-content marker. See
/// `stage.rs`'s `StageOptions::trusted_content` for the marker's meaning at
/// commit time.
///
/// `at` is where the walk found the node, as [`clear_staged_delete`] takes it.
async fn update_leaf(
    state: &Arc<State>,
    repository: &Arc<RepositoryContext>,
    node_id: NodeID,
    at: (NodeID, u64),
    content: LeafContent,
) -> Result<(), StateError> {
    let block = state
        .block(repository.clone(), NodeBlock::index(node_id))
        .await?;
    if !state.node_change_in_place(&block, node_id, at, |held| {
        held.set_content(content.address, content.size, content.mode);
        held.set_trusted_content(true);
        true
    }) {
        return Err(NodeNotFound.into());
    }
    Ok(())
}

/// Resolve `path` to a node and stage it (and, for a directory, its whole
/// subtree) as deleted, without touching a real filesystem path -- the
/// metadata-free equivalent of `delete()`/WebDAV `DELETE`.
///
/// Returns `Ok(None)`, not an error, when `path` doesn't resolve to a live
/// node (never staged, already staged-delete, or the path plain doesn't
/// exist) -- matching the WebDAV `DELETE` contract this backs, which is
/// idempotent: deleting an absent path is not an error (see
/// `crates/cascade-webdav/src/handler/delete.rs`, which calls unconditionally
/// whenever no conditional header is present).
pub async fn stage_delete_from_facts(
    repository: Arc<RepositoryContext>,
    state: Arc<State>,
    path: &str,
) -> Result<Option<NodeID>, StageError> {
    let Some(target) = own_node_at(&repository, &state, path)
        .await
        .forward::<StageError>("resolving delete target")?
    else {
        return Ok(None);
    };
    let node = state
        .node(repository.clone(), target)
        .await
        .forward::<StageError>("reading delete target node")?;
    if node.is_staged_delete() {
        return Ok(None);
    }

    let Ok(relative_path) = RelativePath::from_str(path);
    crate::stage::stage_delete(
        repository,
        state,
        relative_path,
        target,
        NodeFlags::empty(),
        Arc::new(StageStats::default()),
        None,
    )
    .await?;
    Ok(Some(target))
}

/// The node `path` names in `state`'s own tree, `None` where it names none
/// (a root included).
///
/// These functions stage into `state` itself, so a path that crosses a link
/// into another repository is refused rather than answered: the node found
/// there is numbered in the linked repository, where the same id names an
/// unrelated node of `state` (see `FoundNode`).
async fn own_node_at(
    repository: &Arc<RepositoryContext>,
    state: &State,
    path: &str,
) -> Result<Option<NodeID>, StateError> {
    let found = match state.locate_node(repository.clone(), path).await {
        Ok(found) => found,
        Err(e) if e.is_node_not_found() => return Ok(None),
        Err(e) => return Err(e),
    };
    if found.crossed_link() {
        return Err(StateError::from(InvalidArguments {
            reason: format!(
                "{path} is inside a linked repository, which direct staging does not write"
            ),
        }));
    }
    Ok(found.is_valid().then(|| found.own_node()).flatten())
}

/// Split `path`'s final component off from its parent path (`""` for a
/// repository-root parent).
fn split_leaf(path: &str) -> (&str, &str) {
    let trimmed = path.trim_matches('/');
    trimmed.rsplit_once('/').unwrap_or(("", trimmed))
}

/// Reparent and/or rename the node at `from_path` to `to_path`, creating any
/// missing ancestor directory under `to_path` and staging any existing node
/// already at `to_path` as deleted (overwrite semantics -- WebDAV `MOVE`'s
/// caller, `crates/cascade-webdav/src/handler/copy_move.rs`, has already
/// checked the `Overwrite` header before ever calling `rename()`), without
/// touching a real filesystem path. Returns the moved node's `NodeID` (a
/// move keeps the node's identity -- see `State::node_move_staged`).
///
/// `from_path` must resolve to a live (non-staged-delete) node; this is the
/// metadata-free equivalent of `rename()`/WebDAV `MOVE` for a source that
/// already has one, which is the only case this is called for (see
/// `direct_write.rs`'s `rename` in the `cascade-fs-lore` crate).
pub async fn stage_move_from_facts(
    repository: Arc<RepositoryContext>,
    state: Arc<State>,
    from_path: &str,
    to_path: &str,
) -> Result<NodeID, StageError> {
    let Some(from_id) = own_node_at(&repository, &state, from_path)
        .await
        .forward::<StageError>("resolving move source")?
    else {
        return Err(NodeNotFound.into());
    };
    let from_node = state
        .node(repository.clone(), from_id)
        .await
        .forward::<StageError>("reading move source node")?;
    if from_node.is_staged_delete() {
        return Err(NodeNotFound.into());
    }

    // What can refuse the move is checked before anything is staged: the
    // destination's delete below isn't undone when a later step fails, so a
    // refusal after it left the replaced node staged deleted. When the
    // destination resolves to the source itself (names fold, so a rename that
    // changes only the case does) there is nothing to replace: staging it
    // deleted was deleting the source, and then refusing to move a deleted
    // node.
    let (to_parent_path, to_name) = split_leaf(to_path);
    if let Err(error) = node::validate_node_name_for_store(to_name) {
        return Err(InvalidArguments {
            reason: format!("destination name is not storable: {error}"),
        }
        .into());
    }
    let from_folded = from_path.trim_matches('/').to_lowercase();
    if to_path
        .trim_matches('/')
        .to_lowercase()
        .strip_prefix(from_folded.as_str())
        .is_some_and(|rest| rest.starts_with('/'))
    {
        return Err(InvalidArguments {
            reason: "destination is inside the node being moved".into(),
        }
        .into());
    }

    if let Some(to_id) = own_node_at(&repository, &state, to_path)
        .await
        .forward::<StageError>("resolving move destination")?
        && to_id != from_id
    {
        let to_node = state
            .node(repository.clone(), to_id)
            .await
            .forward::<StageError>("reading move destination node")?;
        if !to_node.is_staged_delete() {
            let Ok(to_relative_path) = RelativePath::from_str(to_path);
            crate::stage::stage_delete(
                repository.clone(),
                state.clone(),
                to_relative_path,
                to_id,
                NodeFlags::empty(),
                Arc::new(StageStats::default()),
                None,
            )
            .await?;
        }
    }

    let to_parent = if to_parent_path.is_empty() {
        ROOT_NODE
    } else {
        stage_directory_from_facts(repository.clone(), state.clone(), to_parent_path)
            .await
            .forward::<StageError>("ensuring move destination parent")?
    };

    let permit = state
        .moves_permit()
        .await
        .forward::<StageError>("taking the moves permit")?;
    state
        .node_move_staged(
            repository.clone(),
            from_id,
            to_parent,
            (to_name, hash::hash_string(to_name)),
            &permit,
            false,
        )
        .await
        .forward::<StageError>("moving node")?;

    // A moved file is staged, as is every file under a moved folder, and a
    // staged file's address counts only with the trust marker (`commit.rs`).
    // Without it, commit read the file from a working tree this instance
    // doesn't have (`FileNotFound`). The addresses are the ones the nodes
    // already had, committed or staged by these functions, so they are
    // already hashed and stored.
    if from_node.is_file() {
        if !from_node.has_trusted_content() {
            mark_trusted(
                &state,
                &repository,
                from_id,
                (to_parent, hash::hash_string(to_name)),
            )
            .await
            .forward::<StageError>("marking the moved file trusted")?;
        }
    } else {
        mark_subtree_trusted(&state, &repository, from_id)
            .await
            .forward::<StageError>("marking the moved folder's files trusted")?;
    }

    Ok(from_id)
}

/// Sets the trust marker on every live file beneath `node_id`.
async fn mark_subtree_trusted(
    state: &Arc<State>,
    repository: &Arc<RepositoryContext>,
    node_id: NodeID,
) -> Result<(), StateError> {
    let mut pending = vec![node_id];
    while let Some(parent_id) = pending.pop() {
        let mut children =
            StateNodeChildrenIterator::new(state.clone(), repository.clone(), parent_id).await?;
        while let Some((child_id, child)) = children.next().await? {
            if child.is_staged_delete() || child.is_discarded() {
                continue;
            }
            if child.is_directory() {
                pending.push(child_id);
            } else if child.is_file() && !child.has_trusted_content() {
                mark_trusted(state, repository, child_id, (parent_id, child.name_hash)).await?;
            }
        }
    }
    Ok(())
}

/// Sets the trust marker on a file node whose address is already its content's.
///
/// `at` is where the caller found the node, its parent and name hash. A node
/// a concurrent move or delete took away since is left alone: whoever moved
/// it marks it where it went.
async fn mark_trusted(
    state: &Arc<State>,
    repository: &Arc<RepositoryContext>,
    node_id: NodeID,
    at: (NodeID, u64),
) -> Result<(), StateError> {
    let block = state
        .block(repository.clone(), NodeBlock::index(node_id))
        .await?;
    state.node_change_in_place(&block, node_id, at, |held| {
        held.set_trusted_content(true);
        true
    });
    Ok(())
}
