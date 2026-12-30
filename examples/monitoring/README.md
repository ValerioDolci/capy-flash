# Watch capy-flash in Grafana

Prometheus collects the metrics. Grafana displays them. This example runs all three
processes on one machine, outside containers.

## Start collecting

Add `--metrics` to your usual capy-flash command. Run
`curl -fsS http://127.0.0.1:8080/metrics` and look for `capy_flash_engine_loaded 1`.

Using an API key? Add `-H "Authorization: Bearer $NINFER_API_KEY"` to curl.
In [prometheus.yml](prometheus.yml), uncomment `authorization` and set
`credentials_file` to the file containing your key.

If Prometheus is running, copy the job into `scrape_configs` and reload it.
Otherwise, start it from the repository root.

```sh
prometheus --config.file=examples/monitoring/prometheus.yml --web.listen-address=127.0.0.1:9090
```

Check that `capy-flash` is **UP** on the [Targets page](http://127.0.0.1:9090/targets).

## Set up Grafana

1. Open [Grafana](http://localhost:3000). Under **Connections → Add new connection**,
   find **Prometheus** and click **Add new data source**.
2. Enter `http://127.0.0.1:9090`, set **Scrape interval** to `5s` and click **Save & test**.
3. Go to **Dashboards → New → Import**. Upload [grafana-dashboard.json](grafana-dashboard.json),
   click **Import** and select the source, job and instance.

Send a prompt. **Prefill** shows prompt processing and **Decode** shows output speed.
Allow two samples for rates to appear. Drag across a spike to zoom in on all charts.

Grafana refreshes every 10 seconds. Change that in the top bar. To collect samples
more or less often, change `scrape_interval` in Prometheus and match it in Grafana.

![Dashboard with simulated data from two GPUs](preview.png)

[Metric definitions](../../docs/serving/endpoints.md#prometheus-metrics) ·
[Grafana setup](https://grafana.com/docs/grafana/latest/datasources/prometheus/configure/) ·
[Dashboard import](https://grafana.com/docs/grafana/latest/dashboards/build-dashboards/import-dashboards/)
