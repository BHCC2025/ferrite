//! TP rank 1 of the Inkling-2-Small server: loads this rank's half of the model and replays the server's (rank 0's)
//! model calls until it stops. tools/tp2.sh starts it on the peer as `inks-follow <pack> follow` (FOLLOW=<pack>).
//! Environment: FE_TP_RANK (1), FE_TP_WORLD (2), FE_TP_ADDR (rank 0's fabric address:port), the serving shape as on
//! rank 0 (INKS_CTX, INKS_CHUNK, INKS_LANES; checked at connect), FE_FOLLOW_SPIN_MS / FE_FOLLOW_PIN.
use anyhow::{bail, ensure, Context, Result};
use fe_inks::model::{with_served, Opts};

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() != 2 || a[1] != "follow" {
        bail!("usage: inks-follow <pack dir> follow");
    }
    let env = |n: &str| std::env::var(n).with_context(|| format!("{n} is not set"));
    let rank: usize = env("FE_TP_RANK")?.parse()?;
    let world: usize = std::env::var("FE_TP_WORLD").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    ensure!(rank == 1 && world == 2, "inks-follow is TP rank 1 of 2 (FE_TP_RANK={rank}, FE_TP_WORLD={world})");
    let addr = env("FE_TP_ADDR")?;
    let ctx: usize = std::env::var("INKS_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(131072);
    let n = with_served(std::path::Path::new(&a[0]), rank, world, &addr, Opts::from_env(ctx), |m| m.follow())?;
    eprintln!("inks-follow: {n} calls replayed, stopping");
    Ok(())
}
