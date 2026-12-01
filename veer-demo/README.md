# Veer demo

[Watch the 66-second demo recording](veer-upgrade.mp4). Three streaming clients continued receiving output as GPT-OSS-120B moved from vLLM 0.30.0 to 0.31.0 on one B200. The longest aggregate gap between token deliveries was 2.26 seconds, and all requests completed successfully through the upgrade.

From this folder on Windows, run `.\Open-VeerDemo.ps1` and open <http://127.0.0.1:8765/>. Keep the launcher open. It reconnects to an active demo job or requests one B200 for 30 minutes. Use `-JobId <id>` to choose a specific job and `-Port <port>` to choose a different local port.

Once the source engine is ready, three clients continuously send 64-token synthetic prompts and request 128 output tokens. Click **Upgrade to v0.31.0** once. Veer prepares the target beside the serving engine, attempts to transfer in-flight requests and switches traffic. The dashboard reads the active driver version from the router and displays fallback or rollback events when they occur. The upgrade runs once per allocation. Closing the browser or SSH tunnel leaves the allocation running until its Slurm time limit.

Throughput counts streamed output tokens over five seconds. TTFT is the 30-second median of request-to-first-output latency. TBT is the 30-second median inter-token latency, with multi-token chunks apportioned across their tokens. All times are measured by streaming clients on the compute node. The graph keeps the last two minutes and marks upgrade preparation and traffic release.

On the B200, the target engine skips FlashInfer autotuning during its paced startup. After the upgrade, the event list and `upgrade_delivery.json` report the longest interval without output across all three clients, including the last delivery before the trigger and the first delivery after the response, with a five-second observation timeout if output stalls. A gap of five seconds or more can drain the dashboard's throughput window.

The cluster copy is under `/blue/juwang.ucf/ha819187.ucf/research/veer-llm-engine-upgrades/veer-demo/`. Each job writes its state and engine logs to `results/veer-demo-<job-id>/`. The gateway binds a private Unix socket on the SSH login node. Only the local forwarded port serves the dashboard. The router's `/state` response includes the additive `serving_version` field used by the demo.
