//! Contiguous `simsimd` `f16` vector arena (`MaxSim`) and weighted RRF hybrid search.

pub mod arena;
pub mod rrf;

pub use arena::{ArenaEntry, ArenaHit, VectorArena};
pub use rrf::{
    RRF_K, SimilarFilter, find_similar, find_similar_to_image, find_similar_with_filters,
    hybrid_search,
};
