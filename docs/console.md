# Sandstone web console

Start the API server from the development branch and open its address in a
browser. The [quick start](../README.md#linux-quick-start) uses
`http://127.0.0.1:8080/`. The v0.1.0 tag has the earlier dashboard.
The updated console comes from [Basalt](https://github.com/jesdga95/basalt/tree/986919fed406afd71213e02418ae85f9875cac50/serve/web).

## Console and Requests

The console shows live throughput, slots, hardware and logs. The model menu
lets you load or unload a model. Sleep and Wake require engine support.
If another model takes over before a sleep or wake request arrives, refresh
the selection and try again.

Open **Requests** at `/api-monitor` to see timings, prompts and responses.
Anyone with access to the request data can read those conversations.
Keep the server on loopback or restrict access and configure an API key.
The HTML and static files load before authentication. The data routes use
the server's API key when one is configured.

## Chat and Salty

**Chat** streams text from the loaded model. The tab keeps chat history
and the latest benchmark in session storage. Enabling **Salty** lets the
model request live console metrics and search or read Markdown under
`docs/`. Keep private material out of that directory. The helper has no
route to fetch the server configuration file or startup command.

## Benchmark

Choose **Share → Benchmark** while the server is idle. The console runs
conversation, structured JSON, prose and prefill in order with thinking
off. **Run again** repeats all four requests.

| Configured context | Output limits for the first three requests | Prefill filler | Prefill output limit |
|---|---|---|---|
| Below 24,576 tokens or unknown | 128 tokens each | Up to 2,048 characters | 32 tokens |
| 24,576 tokens or more | 1,200 / 8,192 / 1,200 tokens | 32,700 characters | 32 tokens |

The short benchmark measures speed and can truncate responses. The cutoff
leaves room for the prompt template and differences between tokenizers.
It does not change the server's context allocation. Compare results only
within the same mode, model and settings. For the controlled llama.cpp
comparison, see the [benchmark setup](../README.md#text-generation).
