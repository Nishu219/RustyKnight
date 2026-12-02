mod engine;
use engine::uci::UCIEngine;

fn main() {
    engine::constants::init_lmr_table();
    engine::worker::init_cuckoo();
    let mut engine = UCIEngine::new();
    engine.run();
}
