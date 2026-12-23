//! GPU-resident DFlash drafter: persistent context K/V on GPU and one command buffer per `commit_ctx` or
//! `draft_block` (one readback of logits + selector hidden projection at the end of `draft_block`).
use super::{MuseDFlash, Selector};
use crate::backend::{Backend, Buf, GpuTensor};
use crate::cpu_worker::TMAX;
use crate::deepseek::mat::dev::Dev;
use crate::weights::dot;

pub(super) struct DFlashGpu {
    max_ctx: usize,
    max_b: usize,
    n: usize, nh: usize, nkv: usize, hd: usize, n_ff: usize, rank: usize, n_voc: usize,
    kc: Vec<Buf>, vc: Vec<Buf>,
    attn_norm: Vec<Buf>, q_norm: Vec<Buf>, k_norm: Vec<Buf>, ffn_norm: Vec<Buf>,
    attn_conv_b: Vec<Option<Buf>>, ffn_conv_b: Vec<Option<Buf>>,
    enc_norm: Buf, out_norm: Buf,
    x: Buf, h: Buf, q_in: Buf, dyn_w: Buf, qs: Buf, ks: Buf, vs: Buf, qn: Buf, kn: Buf, att: Buf, o: Buf, tmp: Buf,
    fg: Buf, fu: Buf, fd: Buf, ws: Buf, feats_buf: Buf, fc_out: Buf, h_draft: Buf, logits: Buf, step: Buf,
    ctx_len: usize,
    history: Vec<Vec<f32>>,
}

fn put_w(be: &dyn Backend, w: &[f32]) -> Option<Buf> {
    let b = be.alloc(4 * w.len()).ok()?;
    be.put(w, &b, 0).ok()?;
    Some(b)
}

impl DFlashGpu {
    pub fn new(be: &dyn Backend, dflash: &MuseDFlash, n_voc: usize) -> Option<Self> {
        if crate::cuda::kv_k_mode() != 0 || crate::cuda::kv_v_mode() != 0 || be.name() != "vulkan" { return None; }
        let (n, nh, nkv, hd) = (dflash.n_embd, dflash.n_head, dflash.n_head_kv, dflash.head_dim);
        let kvw = nkv * hd;
        let n_ff = dflash.layers.first()?.gate.rows;
        let rank = dflash.selector.as_ref().map(|s| s.rank).unwrap_or(0);
        let max_ctx = 2048usize;
        let max_b = 64usize;
        let ok_mat = |m: &crate::deepseek::mat::Mat| !m.host_only() && m.gpu.is_some();
        if !ok_mat(&dflash.fc) { return None; }
        if let Some(sel) = &dflash.selector { if !ok_mat(&sel.hidden) { return None; } }
        for l in &dflash.layers {
            for m in [&l.wq, &l.wk, &l.wv, &l.wo, &l.gate, &l.up, &l.down] { if !ok_mat(m) { return None; } }
            if let Some(cv) = &l.attn_conv { if !ok_mat(&cv.proj) { return None; } }
            if let Some(cv) = &l.ffn_conv { if !ok_mat(&cv.proj) { return None; } }
        }
        let alloc = |bytes: usize| -> Option<Buf> { be.alloc(bytes).ok() };
        let mut kc = Vec::new(); let mut vc = Vec::new();
        for _ in 0..dflash.layers.len() {
            kc.push(alloc(max_ctx * kvw * 2)?); vc.push(alloc(max_ctx * kvw * 2)?);
        }
        let mut attn_norm = Vec::new(); let mut q_norm = Vec::new(); let mut k_norm = Vec::new(); let mut ffn_norm = Vec::new();
        let mut attn_conv_b = Vec::new(); let mut ffn_conv_b = Vec::new();
        for l in &dflash.layers {
            attn_norm.push(put_w(be, &l.attn_norm)?);
            q_norm.push(put_w(be, &l.q_norm)?);
            k_norm.push(put_w(be, &l.k_norm)?);
            ffn_norm.push(put_w(be, &l.ffn_norm)?);
            attn_conv_b.push(l.attn_conv.as_ref().and_then(|cv| put_w(be, &cv.base)));
            ffn_conv_b.push(l.ffn_conv.as_ref().and_then(|cv| put_w(be, &cv.base)));
        }
        let enc_norm = put_w(be, &dflash.enc_norm)?;
        let out_norm = put_w(be, &dflash.out_norm)?;
        be.sync().ok()?;
        let b4 = |rows: usize, cols: usize| alloc(4 * rows * cols);
        Some(Self {
            max_ctx, max_b, n, nh, nkv, hd, n_ff, rank, n_voc, kc, vc, attn_norm, q_norm, k_norm, ffn_norm, attn_conv_b, ffn_conv_b,
            enc_norm, out_norm,
            x: b4(max_b, n)?, h: b4(max_b, n)?, q_in: b4(max_b, n)?,
            dyn_w: alloc(4 * max_b * 2 * dflash.conv_k * (n / dflash.conv_gs))?,
            qs: b4(max_b, nh * hd)?, ks: b4(max_b, kvw)?, vs: b4(max_b, kvw)?, qn: b4(max_b, nh * hd)?, kn: b4(max_b, kvw)?,
            att: b4(max_b, nh * hd)?, o: b4(max_b, n)?, tmp: b4(max_b, n)?,
            fg: b4(max_b, n_ff)?, fu: b4(max_b, n_ff)?, fd: b4(max_b, n)?, ws: alloc(4 * 32usize * nh * (max_ctx + max_b))?,
            feats_buf: b4(max_b, dflash.fc.cols)?, fc_out: b4(max_b, n)?, h_draft: b4(max_b, n)?,
            logits: alloc(4 * (max_b * n_voc + max_b * rank.max(1) + 64))?, step: alloc(4 * 2 * max_b)?,
            ctx_len: 0, history: Vec::new(),
        })
    }

    pub fn reset(&mut self) { self.ctx_len = 0; self.history.clear(); }

    fn gemv_gt(be: &dyn Backend, gt: &GpuTensor, x: u64, y: u64, nt: usize) -> anyhow::Result<()> {
        if nt <= TMAX { be.gemvn(gt, x, gt.cols, y, gt.rows, nt) } else { be.gemm_dense(gt, nt, x, gt.cols, y, gt.rows, 0) }
    }

    pub fn commit_ctx(&mut self, be: &dyn Backend, d: &Dev, dflash: &MuseDFlash, feats: &[Vec<f32>]) -> bool {
        if feats.is_empty() { return true; }
        let nt = feats.len();
        if nt > self.max_b || self.ctx_len + nt > self.max_ctx { return false; }
        let (n, kvw, hd) = (self.n, self.nkv * self.hd, self.hd);
        let mut flat = Vec::with_capacity(nt * dflash.fc.cols);
        for f in feats { if f.len() != dflash.fc.cols { return false; } flat.extend_from_slice(f); }
        macro_rules! gt { ($e:expr) => { match $e { Ok(v) => v, Err(_) => return false } } }
        gt!(be.put(&flat, &self.feats_buf, 0));
        let steps: Vec<i32> = (0..nt).flat_map(|t| [(self.ctx_len + t) as i32, 0i32]).collect();
        gt!(be.put(&steps, &self.step, 0));
        gt!(Self::gemv_gt(be, d.tensor(dflash.fc.gpu.unwrap()), self.feats_buf.addr(), self.fc_out.addr(), nt));
        gt!(be.rms_norm(self.fc_out.addr(), n, self.enc_norm.addr(), self.x.addr(), n, n, nt, dflash.eps));
        for (il, dl) in dflash.layers.iter().enumerate() {
            gt!(Self::gemv_gt(be, d.tensor(dl.wk.gpu.unwrap()), self.x.addr(), self.ks.addr(), nt));
            gt!(Self::gemv_gt(be, d.tensor(dl.wv.gpu.unwrap()), self.x.addr(), self.vs.addr(), nt));
            gt!(be.rms_norm(self.ks.addr(), hd, self.k_norm[il].addr(), self.kn.addr(), hd, hd, nt * self.nkv, dflash.eps));
            gt!(be.rope_neox(self.kn.addr(), hd, nt * self.nkv, self.nkv, hd, self.step.addr(), dflash.rope_base));
            gt!(be.kv_store(self.kn.addr(), self.vs.addr(), self.kc[il].addr(), self.vc[il].addr(), kvw, nt, self.step.addr(), hd));
        }
        if be.sync().is_err() { return false; }
        self.ctx_len += nt;
        self.history.extend(feats.iter().cloned());
        true
    }

    pub fn draft_block(&self, be: &dyn Backend, d: &Dev, target: &super::super::forward::MuseModel, dflash: &MuseDFlash, anchor: u32, k_eff: usize) -> Option<Vec<u32>> {
        let k_eff = k_eff.min(dflash.block_size.saturating_sub(1));
        if k_eff == 0 { return Some(Vec::new()); }
        let b_len = k_eff + 1;
        if b_len > self.max_b || self.ctx_len >= self.max_ctx { return None; }
        let (n, nh, nkv, hd, ne, kvw, n_ff) = (self.n, self.nh, self.nkv, self.hd, self.n, self.nkv * self.hd, self.n_ff);
        let start = self.ctx_len;
        macro_rules! gt { ($e:expr) => { match $e { Ok(v) => v, Err(_) => return None } } }

        let mut x0 = vec![0f32; b_len * n];
        target.embed_tok(anchor, &mut x0[..n]);
        let mut mask_emb = vec![0f32; n];
        target.embed_tok(dflash.mask_token_id, &mut mask_emb);
        for t in 1..b_len { x0[t * n..(t + 1) * n].copy_from_slice(&mask_emb); }
        let pos_arr = vec![start as i32, 0];
        gt!(be.put(&x0, &self.x, 0));
        gt!(be.put(&pos_arr, &self.step, 0));
        let scale = 1.0 / (hd as f32).sqrt();

        for (il, dl) in dflash.layers.iter().enumerate() {
            gt!(be.rms_norm(self.x.addr(), ne, self.attn_norm[il].addr(), self.h.addr(), ne, ne, b_len, dflash.eps));
            if let (Some(cv), Some(cb)) = (&dl.attn_conv, &self.attn_conv_b[il]) {
                gt!(Self::gemv_gt(be, d.tensor(cv.proj.gpu.unwrap()), self.h.addr(), self.dyn_w.addr(), b_len));
                gt!(be.dflash2_conv(self.h.addr(), self.dyn_w.addr(), cb.addr(), self.q_in.addr(), ne, dflash.conv_gs, dflash.conv_k, b_len, 0));
            } else {
                gt!(be.dtod(&self.h, 0, &self.q_in, 0, 4 * b_len * ne));
            }
            gt!(Self::gemv_gt(be, d.tensor(dl.wq.gpu.unwrap()), self.q_in.addr(), self.qs.addr(), b_len));
            gt!(Self::gemv_gt(be, d.tensor(dl.wk.gpu.unwrap()), self.q_in.addr(), self.ks.addr(), b_len));
            gt!(Self::gemv_gt(be, d.tensor(dl.wv.gpu.unwrap()), self.q_in.addr(), self.vs.addr(), b_len));
            gt!(be.rms_norm(self.qs.addr(), hd, self.q_norm[il].addr(), self.qn.addr(), hd, hd, b_len * nh, dflash.eps));
            gt!(be.rms_norm(self.ks.addr(), hd, self.k_norm[il].addr(), self.kn.addr(), hd, hd, b_len * nkv, dflash.eps));
            gt!(be.rope_neox(self.qn.addr(), hd, b_len * nh, nh, hd, self.step.addr(), dflash.rope_base));
            gt!(be.rope_neox(self.kn.addr(), hd, b_len * nkv, nkv, hd, self.step.addr(), dflash.rope_base));
            let win = if dflash.swa.get(il).copied().unwrap_or(false) { dflash.swa_window.max(1) } else { 0 };
            gt!(be.attn_dflash_block(self.qn.addr(), self.kc[il].addr(), self.vc[il].addr(), self.kn.addr(), self.vs.addr(), self.att.addr(),
                b_len, nh, nkv, hd, start, kvw, win, self.ws.addr(), self.max_ctx + self.max_b, scale));
            gt!(Self::gemv_gt(be, d.tensor(dl.wo.gpu.unwrap()), self.att.addr(), self.o.addr(), b_len));
            if let (Some(_), Some(cb)) = (&dl.attn_conv, &self.attn_conv_b[il]) {
                gt!(be.dflash2_conv(self.o.addr(), self.dyn_w.addr(), cb.addr(), self.tmp.addr(), ne, dflash.conv_gs, dflash.conv_k, b_len, 1));
                gt!(be.add(self.x.addr(), self.tmp.addr(), b_len * ne));
            } else {
                gt!(be.add(self.x.addr(), self.o.addr(), b_len * ne));
            }

            gt!(be.rms_norm(self.x.addr(), ne, self.ffn_norm[il].addr(), self.h.addr(), ne, ne, b_len, dflash.eps));
            if let (Some(cv), Some(cb)) = (&dl.ffn_conv, &self.ffn_conv_b[il]) {
                gt!(Self::gemv_gt(be, d.tensor(cv.proj.gpu.unwrap()), self.h.addr(), self.dyn_w.addr(), b_len));
                gt!(be.dflash2_conv(self.h.addr(), self.dyn_w.addr(), cb.addr(), self.q_in.addr(), ne, dflash.conv_gs, dflash.conv_k, b_len, 0));
            } else {
                gt!(be.dtod(&self.h, 0, &self.q_in, 0, 4 * b_len * ne));
            }
            gt!(Self::gemv_gt(be, d.tensor(dl.gate.gpu.unwrap()), self.q_in.addr(), self.fg.addr(), b_len));
            gt!(Self::gemv_gt(be, d.tensor(dl.up.gpu.unwrap()), self.q_in.addr(), self.fu.addr(), b_len));
            gt!(be.swiglu(self.fg.addr(), self.fu.addr(), b_len * n_ff));
            gt!(Self::gemv_gt(be, d.tensor(dl.down.gpu.unwrap()), self.fg.addr(), self.fd.addr(), b_len));
            if let (Some(_), Some(cb)) = (&dl.ffn_conv, &self.ffn_conv_b[il]) {
                gt!(be.dflash2_conv(self.fd.addr(), self.dyn_w.addr(), cb.addr(), self.tmp.addr(), ne, dflash.conv_gs, dflash.conv_k, b_len, 1));
                gt!(be.add(self.x.addr(), self.tmp.addr(), b_len * ne));
            } else {
                gt!(be.add(self.x.addr(), self.fd.addr(), b_len * ne));
            }
        }

        gt!(be.rms_norm(self.x.addr() + (4 * ne) as u64, ne, self.out_norm.addr(), self.h_draft.addr(), ne, ne, k_eff, dflash.eps));
        let out_w = d.tensor(target.lm_head_slot()?);
        gt!(Self::gemv_gt(be, out_w, self.h_draft.addr(), self.logits.addr(), k_eff));
        let has_sel = dflash.selector.is_some();
        if let Some(sel) = &dflash.selector {
            let h_off = (k_eff * self.n_voc * 4) as u64;
            gt!(Self::gemv_gt(be, d.tensor(sel.hidden.gpu.unwrap()), self.h_draft.addr(), self.logits.addr() + h_off as u64, k_eff));
        }
        let n_read = k_eff * self.n_voc + if has_sel { k_eff * self.rank } else { 0 };
        let raw = gt!(be.get(&self.logits, 0, n_read));
        Some(select_tokens(dflash.selector.as_ref(), &raw, self.n_voc, self.rank, anchor, k_eff))
    }

    pub fn replay_cpu(self, dflash: &mut MuseDFlash) {
        dflash.reset_cpu_only();
        for ch in self.history.chunks(256) { dflash.commit_ctx_cpu(ch); }
    }
}

fn top_k_rows(row: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut best: Vec<(usize, f32)> = Vec::with_capacity(k);
    for (i, &v) in row.iter().enumerate() {
        if best.len() < k {
            best.push((i, v));
            if best.len() == k { best.sort_by(|a, b| b.1.total_cmp(&a.1)); }
        } else if v.total_cmp(&best[k - 1].1).is_gt() {
            best[k - 1] = (i, v);
            let mut j = k - 1;
            while j > 0 && best[j].1.total_cmp(&best[j - 1].1).is_gt() { best.swap(j, j - 1); j -= 1; }
        }
    }
    best
}

fn select_tokens(sel: Option<&Selector>, raw: &[f32], n_voc: usize, rank: usize, anchor: u32, k_eff: usize) -> Vec<u32> {
    if let Some(sel) = sel {
        let k_top = sel.top_k.min(n_voc).max(1);
        let cands: Vec<Vec<(usize, f32)>> = (0..k_eff).map(|p| top_k_rows(&raw[p * n_voc..(p + 1) * n_voc], k_top)).collect();
        let mut pred = anchor;
        let mut out_toks = Vec::with_capacity(k_eff);
        let mut pred_vec = vec![0.0f32; rank];
        let mut succ_vec = vec![0.0f32; rank];
        let mut q_vec = vec![0.0f32; rank];
        for (pos, cands) in cands.iter().enumerate() {
            sel.pred.row_into(pred as usize, &mut pred_vec);
            let hp = &raw[k_eff * n_voc + pos * rank..k_eff * n_voc + (pos + 1) * rank];
            for r in 0..rank { q_vec[r] = pred_vec[r] * hp[r]; }
            let mut best_tok = cands[0].0 as u32;
            let mut best_s = f32::NEG_INFINITY;
            for &(idx, u) in cands {
                sel.succ.row_into(idx, &mut succ_vec);
                let s = u + dot(&q_vec, &succ_vec);
                if s > best_s { best_s = s; best_tok = idx as u32; }
            }
            pred = best_tok;
            out_toks.push(pred);
        }
        out_toks
    } else {
        (0..k_eff).map(|i| crate::ops::argmax(&raw[i * n_voc..(i + 1) * n_voc]) as u32).collect()
    }
}
