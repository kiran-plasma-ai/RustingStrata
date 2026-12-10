// Allowed forms for .semgrep/rules/strata-rust.yaml. Not compiled.

// ok: strata-prompt-cache-key-shape
fn prompt_cache_key(pk: &Parked) -> u64 {
    let mut h = DefaultHasher::new();
    pk.owner.hash(&mut h);
    pk.parts.len().hash(&mut h);
    h.finish()
}

// ok: strata-prompt-cache-tmp-cleanup
fn write_prompt_cache_job(job: PromptCacheJob) -> anyhow::Result<()> {
    let tmp = job.path.with_extension("tmp");
    let run = (|| -> anyhow::Result<()> {
        let f = std::fs::File::create(&tmp)?;
        write_states_to(&mut f, job.fingerprint, &[&job.state])?;
        std::fs::rename(&tmp, &job.path)?;
        Ok(())
    })();
    if run.is_err() { let _ = std::fs::remove_file(&tmp); }
    run
}

fn reset_live(st: &mut Stats) {
    st.finish_request();
}

struct CachedModel {
    prompt_cache_path: Option<PathBuf>,
}
