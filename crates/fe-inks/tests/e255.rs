//! The map and the two-rank split checked on the real E255 pack's headers (no weights): every tensor classified
//! with its shape, nothing missing, each rank's slices disjoint and complete, and the per-rank byte totals.
//!
//! Fixtures: `INKS_E255_HEADERS` (default crates/fe-inks/fixtures/e255, where fixtures/fetch-e255-headers.sh puts them) holds `headers/<file>.safetensors.json`
//! (each file's header as stored, fetched with HTTP range reads), `model.safetensors.index.json`, `config.json`,
//! and `../e255-tree.json` (the HF file listing with sizes). Without that folder the tests say so and pass.
use fe_inks::config::InksConfig;
use fe_inks::map::{self, Group};
use fe_inks::plan::{check_partition, RankPlan};
use fe_inks::st::MultiSt;
use std::path::PathBuf;

fn dir() -> Option<PathBuf> {
    let d: PathBuf = std::env::var("INKS_E255_HEADERS").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/e255"));
    if d.join("headers").is_dir() {
        Some(d)
    } else {
        eprintln!("SKIPPED: no E255 header fixtures at {d:?} (set INKS_E255_HEADERS)");
        None
    }
}

fn open() -> Option<(InksConfig, MultiSt)> {
    let d = dir()?;
    // the engine config path: the pack config checked against the source config, log_scaling_n_floor 8192
    let c = InksConfig::load_pack(&d).unwrap();
    assert_eq!(c.text.log_scaling_n_floor, 8192.0);
    let st = MultiSt::open_headers(&d.join("headers")).unwrap();
    Some((c, st))
}

const GIB: f64 = (1u64 << 30) as f64;

#[test]
fn headers_match_the_published_files_and_the_index() {
    let Some(d) = dir() else { return };
    let st = MultiSt::open_headers(&d.join("headers")).unwrap();
    // file sizes implied by the headers == the sizes Hugging Face lists (so the headers are byte-exact)
    let tree: serde_json::Value = serde_json::from_slice(&std::fs::read(d.join("../e255-tree.json")).unwrap()).unwrap();
    let sizes: std::collections::HashMap<String, u64> =
        tree.as_array().unwrap().iter().map(|x| (x["path"].as_str().unwrap().to_string(), x["size"].as_u64().unwrap())).collect();
    assert_eq!(st.files.len(), 122);
    for f in &st.files {
        assert_eq!(Some(&f.size), sizes.get(&f.name), "{}", f.name);
    }
    let idx: serde_json::Value = serde_json::from_slice(&std::fs::read(d.join("model.safetensors.index.json")).unwrap()).unwrap();
    let listed = st.check_index(&idx).unwrap();
    let mtp = st.tensors.values().filter(|i| st.files[i.file].name == "mtp.safetensors").count();
    // the index lists everything but mtp.safetensors
    assert_eq!(listed + mtp, st.tensors.len());
    assert_eq!(listed, 222_813);
    let data: u64 = st.tensors.values().map(|i| i.bytes).sum();
    let in_index: u64 = st.tensors.values().filter(|i| st.files[i.file].name != "mtp.safetensors").map(|i| i.bytes).sum();
    assert_eq!(in_index, idx["metadata"]["total_size"].as_u64().unwrap());
    eprintln!("E255: {} files, {} tensors, {} data bytes ({:.3} GiB)", st.files.len(), st.tensors.len(), data, data as f64 / GIB);
}

#[test]
fn every_tensor_is_mapped_and_the_rates_are_the_published_ones() {
    let Some((c, st)) = open() else { return };
    let m = map::check(&c, &st).unwrap();
    assert_eq!(m.len(), st.tensors.len());
    let want = map::expected_names(&c).len() + map::mtp_expected_names(&c).len();
    // expected_names lists the tower's projector only; the rest of the vision tower is mapped by prefix
    let vision = m.values().filter(|e| e.group == Group::Vision).count();
    assert_eq!(m.len(), want - 2 + vision);
    let bits = map::expert_bits(&c, &st).unwrap();
    let mut gu = std::collections::BTreeMap::new();
    let mut dn = std::collections::BTreeMap::new();
    for l in &bits {
        for &(g, d) in l {
            *gu.entry((g * 2.0) as u32).or_insert(0) += 2; // gate and up
            *dn.entry((d * 2.0) as u32).or_insert(0) += 1;
        }
    }
    let v = |m: &std::collections::BTreeMap<u32, u32>| m.iter().map(|(k, v)| (*k, *v)).collect::<Vec<_>>();
    assert_eq!(v(&gu), vec![(3, 11_512), (4, 8_418), (5, 7_970), (6, 4_896), (7, 2_554), (8, 1_514)]);
    assert_eq!(v(&dn), vec![(3, 1_891), (4, 1_494), (5, 2_644), (6, 3_279), (7, 3_103), (8, 6_021)]);
    let expert_bytes: u64 = m.iter().filter(|(_, e)| e.group == Group::Experts).map(|(n, _)| st.info(n).unwrap().bytes).sum();
    // quantization_details.json: experts.bytes (trellis + suh + svh + mul1)
    assert_eq!(expert_bytes, 187_790_745_600);
}

#[test]
fn tp2_slices_are_exact_and_disjoint_and_the_totals_are_measured() {
    let Some((c, st)) = open() else { return };
    let m = map::check(&c, &st).unwrap();
    let plans: Vec<RankPlan> = (0..2).map(|r| RankPlan::build(&c, &st, &m, r, 2).unwrap()).collect();
    let sharded = check_partition(&st, &plans).unwrap();
    let all: u64 = st.tensors.values().map(|i| i.bytes).sum();
    let solo = RankPlan::build(&c, &st, &m, 0, 1).unwrap();
    assert_eq!(solo.total(), all);
    check_partition(&st, &[solo]).unwrap();
    eprintln!("{sharded} of {} tensors sharded at TP2", st.tensors.len());
    eprintln!("{:<11} {:>16} {:>16} {:>9} {:>9}", "group", "rank 0 B", "rank 1 B", "r0 GiB", "r1 GiB");
    let groups: Vec<Group> = plans[0].bytes.keys().chain(plans[1].bytes.keys()).copied().collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    for g in groups {
        let b = |p: &RankPlan| *p.bytes.get(&g).unwrap_or(&0);
        eprintln!("{:<11} {:>16} {:>16} {:>9.3} {:>9.3}", format!("{g:?}"), b(&plans[0]), b(&plans[1]), plans[0].gib(g), plans[1].gib(g));
    }
    let (t0, t1) = (plans[0].total(), plans[1].total());
    eprintln!("{:<11} {:>16} {:>16} {:>9.3} {:>9.3}", "total", t0, t1, t0 as f64 / GIB, t1 as f64 / GIB);
    eprintln!("plan (section 2 table): ~93.2 / ~92.6 GiB; measured - plan: {:+.2} / {:+.2} GiB", t0 as f64 / GIB - 93.2, t1 as f64 / GIB - 92.6);
    // measured on the E255 headers (70442b51): bytes each rank reads from disk, as stored (MTP bf16)
    assert_eq!((t0, t1), (100_956_485_924, 100_301_099_300));
    assert_eq!(plans[0].bytes[&Group::Experts], 94_150_287_360);
    // the width split gives both ranks exactly half of every expert's sharded parts
    assert_eq!(plans[0].bytes[&Group::Experts], plans[1].bytes[&Group::Experts]);
    assert_eq!(plans[0].bytes[&Group::Attention], plans[1].bytes[&Group::Attention]);
    assert_eq!(plans[0].bytes[&Group::Head], plans[1].bytes[&Group::Head]);
    // rank 1 holds no vision tower; everything else is the same on both ranks
    assert_eq!(t0 - t1, plans[0].bytes[&Group::Vision]);
    assert!(!plans[1].bytes.contains_key(&Group::Vision) || plans[1].bytes[&Group::Vision] == 0);
}
