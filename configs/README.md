# Service configs

Tested systemd user units for the `integration/v184-engine` build on a 16 GB
RX 6800 XT with Vulkan (RADV). The two models share port `8882` and conflict, so
run one at a time.

| file | model | notes |
|---|---|---|
| `systemd/rustingstrata-inkling.service` | Inkling-2-Mini-UD-Q3_K_XL + pi LoRA | `STRATA_DS_PF_TOKENS=512`, chunk 512, q4 KV, 128K context, model-default sampling, reasoning effort `high` |
| `systemd/rustingstrata-iq2s.service` | Qwen4-35B-A3B Ora 2.6bpw | MTP 4 (`STRATA_MTP_ADAPT=1`), host KV, chunk 4096, q4 KV, 128K context, thinking budget 8192, small-quant sampling: min-p 0.01, presence penalty 1.5, repeat penalty 1.0, temp 1.0, top-k 20, top-p 0.95 |
| `tools/logfilter-serve.sh` | shared wrapper | forwards signals to the server and filters routine request/progress log lines |

The units use `%h/strata/bin/rustingstrata` and
`%h/strata/tools/logfilter-serve.sh`; both models also expect their GGUF and
projector files at the paths shown in each unit. `--allowed-hosts` is narrowed
to `host.docker.internal` in this copy; add any LAN clients you need.

## Install

```sh
mkdir -p %h/strata/tools
cp configs/tools/logfilter-serve.sh %h/strata/tools/
chmod 755 %h/strata/tools/logfilter-serve.sh
cp configs/systemd/rustingstrata-inkling.service ~/.config/systemd/user/
cp configs/systemd/rustingstrata-iq2s.service ~/.config/systemd/user/
systemctl --user daemon-reload
# start one:
systemctl --user start rustingstrata-iq2s.service
```

Invoke the binary through a path whose basename is `rustingstrata` (for
example `%h/strata/bin/rustingstrata -> rustingstrata-v22`), so `llm-visuals`
detects it as a RustingStrata server. The units assume the executable symlink
lives at `%h/strata/bin/rustingstrata`.

Qwen4 calibration notes: the checked-in calibration file for this model may
record `mtp 1`; the unit explicitly sets `--mtp 4`, which was measured faster
on this card (standard bench decode 268.6 / 255.4 / 247.5 tok/s at 512 / 4K /
20K, 100% MTP acceptance; observational jcode pelican session 110.4 tok/s
weighted decode at 49.4% aggregate acceptance).
