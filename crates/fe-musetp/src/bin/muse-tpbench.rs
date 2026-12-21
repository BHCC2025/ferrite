//! muse-tpbench: LocalComm collective timing (fe-musetp local.rs bench).
//!   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 muse-tpbench [ordinals 0,1] [rows 1,2,4,8,64,1024] [iters 500]
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let ords: Vec<i32> = a.get(1).map_or("0,1", |s| s).split(',').map(|x| x.parse().unwrap()).collect();
    let rows: Vec<usize> = a.get(2).map_or("1,2,4,8,64,1024", |s| s).split(',').map(|x| x.parse().unwrap()).collect();
    let iters: usize = a.get(3).map_or(500, |s| s.parse().unwrap());
    fe_musetp::local::bench(&ords, &rows, iters)
}
