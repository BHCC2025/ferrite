//! TP rank 1 of the Muse-Glimmer-1.5-30B server: loads this rank's share of the text model (crates/fe-muse
//! engine/tp.rs) in the serving shape rank 0 sends, and replays rank 0's model calls until it stops. tools/tp2.sh
//! starts it on the peer as `muse-follow <checkpoint> follow` (FOLLOW=<checkpoint>); FE_TP_RANK / FE_TP_WORLD /
//! FE_TP_ADDR as tools/tp2.sh sets them; MUSE_GLOBAL_KV as on rank 0 (bf16).
use anyhow::{Result, bail};
use fe_muse::engine::Model;
use fe_muse::engine::tp::{Shape, Tp};

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() != 2 || a[1] != "follow" {
        bail!("usage: muse-follow <checkpoint dir> follow");
    }
    fe_muse::check_arch().map_err(anyhow::Error::msg)?;
    let cx = fe_cuda::Context::new(0)?;
    let Some(mut comm) = fe_musetp::connect_env()? else { bail!("muse-follow: FE_TP_RANK is not set (tools/tp2.sh sets it)") };
    if comm.rank() == 0 {
        bail!("muse-follow is a follower rank (FE_TP_RANK > 0)");
    }
    let sh = Shape::recv(comm.as_mut())?;
    let t = std::time::Instant::now();
    let tp = Tp::new(comm)?;
    let mut m = Model::load_tp(std::path::Path::new(&a[0]), sh.slots, sh.ctx, sh.pages, Some(tp))?;
    eprintln!("muse-follow: rank {} loaded in {:.0} s ({:.2} GB of weights, {:.2} GB K/V; {} slots x {} positions)",
        m.tp.as_ref().map_or(0, |t| t.rank), t.elapsed().as_secs_f64(), m.weight_bytes as f64 / 1e9, m.kv_bytes as f64 / 1e9,
        sh.slots, sh.ctx);
    m.tp.as_mut().unwrap().comm.barrier()?;
    let n = m.follow()?;
    eprintln!("muse-follow: {n} calls replayed, stopping");
    drop(m);
    drop(cx);
    Ok(())
}
