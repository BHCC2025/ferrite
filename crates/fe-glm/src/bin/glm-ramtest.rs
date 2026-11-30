//! Loader test without a card: the RAM-pool experts of some layers into the striped store, `repeat` times over.
//! glm-ramtest MODEL_DIR LAYERS(3,4,5) REPEAT [MIN_FREE_MIB]
use anyhow::Result;
use fe_glm::load;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let model = std::path::PathBuf::from(&a[1]);
    let layers: Vec<usize> = a[2].split(',').filter_map(|x| x.parse().ok()).collect();
    let rep: usize = a[3].parse()?;
    let min_free: u64 = a.get(4).map_or(512, |v| v.parse().unwrap_or(512));
    let _ctx = if std::env::var("RAMTEST_CUDA").is_ok() {
        let c = fe_cuda::Context::new(0)?;
        let b = fe_cuda::HostBuffer::<u8>::alloc(64 << 20)?;
        eprintln!("ramtest: CUDA context on {} and 64 MiB pinned", c.name());
        Some((c, b))
    } else {
        None
    };
    let mut list = Vec::new();
    for _ in 0..rep {
        for &l in &layers {
            for e in fe_tq::model::read_layer(&model.join(format!("experts/L{l:02}.json")))? {
                if e.ram {
                    list.push((l, e));
                }
            }
        }
    }
    let bytes: u64 = list.iter().map(|x| x.1.bytes).sum();
    eprintln!("ramtest: {} experts, {:.2} GiB; before: process {} MiB, free per node {:?}", list.len(), bytes as f64 / (1u64 << 30) as f64,
        load::rss_mib(), load::node_free_mib());
    let exec = load::load_ram(&model, &list, min_free)?;
    eprintln!("ramtest: after: process {:.2} GiB for a store of {:.2} GiB; free per node {:?}", load::rss_mib() as f64 / 1024.0,
        exec.store.bytes as f64 / (1u64 << 30) as f64, load::node_free_mib());
    Ok(())
}
