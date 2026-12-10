// Violations for .semgrep/rules/strata-rust.yaml. Not compiled.

// ruleid: strata-prompt-cache-key-shape
fn prompt_cache_key(pk: &Parked) -> u64 {
    let mut h = DefaultHasher::new();
    pk.owner.hash(&mut h);
    pk.ids.hash(&mut h);
    pk.sys.hash(&mut h);
    h.finish()
}

fn write_prompt_cache_job(job: PromptCacheJob) -> anyhow::Result<()> {
    let tmp = job.path.with_extension("tmp");
    let f = std::fs::File::create(&tmp)?;
    write_states_to(&mut f, job.fingerprint, &[&job.state])?;
    // ruleid: strata-prompt-cache-tmp-cleanup
    std::fs::rename(&tmp, &job.path)?;
    Ok(())
}

fn reset_live(st: &mut Stats) {
    // ruleid: strata-stats-direct-idle
    if st.busy == 0 { st.state = "idle"; }
}

struct CachedModel {
    // ruleid: strata-cache-permanent-seen
    prompt_cache_seen: HashMap<u64, PathBuf>,
}
