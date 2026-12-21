//! muse-tprun: crates/fe-muse's muse-run (the kl.py dumps) with the model as tensor-parallel rank 0; the other rank is
//! muse-follow. Run through tools/tp2.sh: `FE_BIN=target/release/muse-follow FOLLOW=<checkpoint> tools/tp2.sh
//! target/release/muse-tprun --model <checkpoint> --ids .. --out ..` (MUSE_GLOBAL_KV=bf16 in TP_ENV and here).
#[path = "../../../fe-muse/src/bin/muse-run.rs"]
mod muse_run;

use anyhow::{Result, bail};
use fe_muse::engine::Model;
use fe_muse::engine::tp::{Shape, Tp};

fn main() -> Result<()> {
    muse_run::run(|dir, ctx| {
        // MUSE_TP_LOCAL=N: N ranks in this process (musev TP3), else the fabric (tools/tp2.sh)
        let c = match fe_musetp::connect_local(dir)? { Some(c) => Some(c), None => fe_musetp::connect_env()? };
        let Some(mut c) = c else { bail!("muse-tprun: neither MUSE_TP_LOCAL nor FE_TP_RANK is set") };
        if c.rank() != 0 {
            bail!("muse-tprun is TP rank 0 (FE_TP_RANK={})", c.rank());
        }
        Shape { slots: 1, ctx, pages: None }.send(c.as_mut())?;
        let mut m = Model::load_tp(dir, 1, ctx, None, Some(Tp::new(c)?))?;
        m.tp.as_mut().unwrap().comm.barrier()?;
        Ok(m)
    })
}
