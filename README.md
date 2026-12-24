<h1 align="center">
  <img src="assets/agent-lake.png" width="460" alt="Agent Lake — an otter holding a transcript">
</h1>

**Search your coding agent conversations and find the decisions you made.**

Why did we switch from timestamps to order IDs? You remember having that
discussion. Good luck remembering which session it was in.

Agent Lake indexes your ACap archives in SQLite. Search across sessions,
read the surrounding conversation and check the citations in a project handoff.

## Try it offline

From a checkout on Linux or macOS with Python 3.11+ and SQLite FTS5:

```sh
./demo
```

The demo finds the order ID decision in a [sample conversation](examples/demo/conversation.json)
and catches a handoff that cites a turn that never happened. No model or account required.
You still have to read the cited turns to see if they support the claim.

[Search your archive](docs/guide.md#search-your-own-data) ·
[Upgrading an existing lake](docs/migration.md) ·
[Check a draft](docs/guide.md#check-a-draft) ·
[Workloads](docs/workloads.md) ·
[Development](docs/development.md)
