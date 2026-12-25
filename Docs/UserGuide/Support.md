# Support and troubleshooting

This is a free beta, maintained by Génialmanos without any response-time commitment. Open an
[issue](https://github.com/Genialmanos/NativeDeepRL/issues) for a bug or a question, or write to
[Genialmanos@proton.me](mailto:Genialmanos@proton.me).

## Common problems

| Symptom | What to check |
| --- | --- |
| Missing modules or incompatible binary | Build your project with a supported version of Unreal Engine (5.6 to 5.9) and its C++ toolchain; this repository contains no binary |
| The packaged game says that module NativeDeepRL could not be found | The project has no C++ code: add a C++ class to it, or install the plugin in the engine |
| Plugin assets are invisible | Enable Show Plugin Content and confirm the complete plugin Content directory was copied |
| The menu or the log says "Campaigns need the GI_RL_Research GameInstance", or a menu launch lacks its experiment or campaign state | Set Project Settings > Maps & Modes > Game Instance Class to GI_RL_Research; a plugin copy does not install project settings |
| A map, a Blueprint or an interface is missing | Get the complete repository again; the demo assets are in `Content/Demo_Plugin`, `Content/__ExternalActors__` and `Content/__ExternalObjects__` |
| Zero updates in a short run | Check replay minimum experience/minibatch or PPO rollout readiness; collection can be valid without an update |
| Observation/action rejected | Compare dimensions, finite values and bounds; preserve the exact selected/executed action |
| Model load fails | Use the matching algorithm and complete suffix set; verify prefix, format, dimensions and encoding |
| Evaluation changes the learner | Disable recording/updates and exploration; use SetEvaluationMode, not only a greedy action flag |
| Agent does not converge | Inspect rewards, reset distribution, encoding, budgets and held-out evaluation; algorithm availability is not a solve guarantee |
| Saved results disappear after a new clone | Git usually ignores the `Saved` folder of a project; back up your results separately |

Consult the Output Log and the relevant [persistence limits](Persistence.md) before
repeating a failed load. Keep an existing known-good model under a distinct prefix.

## Useful information for a report

Provide engine version, platform, plugin revision and local changes; installation
route; map/runner/adapter names; a minimal reproduction; expected and actual behavior;
observation/action dimensions and bounds; seed, budgets and algorithm settings;
and the relevant log excerpt. For Blueprint wiring, provide a current screenshot
or Unreal text export, including execution connections and interface pins.

For persistence problems, list the full checkpoint set and the Boolean save/load
result. For learning problems, include per-seed metrics and the evaluation protocol,
not only a successful video or average training reward. Remove machine-specific
paths or unrelated private data before sharing a report.

See [Contributing](../../CONTRIBUTING.md) for developer build/test instructions.
