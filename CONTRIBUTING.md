# Contributing

Bug reports, questions and pull requests are welcome. Open an issue before a large change: it
avoids work that cannot be merged.

## Set up a development project

The repository is the plugin itself, without a host project.

1. Create a C++ project with Unreal Engine 5.6, the oldest supported version, if you will change
   assets. For code only, any version from 5.6 to 5.9 works.
2. Clone this repository into its `Plugins` folder.
3. Regenerate the project files and build the editor target.

On Windows, keep the project path short: long build paths can exceed the 260-character limit.

## Build

Set `UE_ROOT` to your engine folder, then run this in PowerShell from the project folder, with your
own project name:

```powershell
$Project = (Resolve-Path './MyProject.uproject').Path
& "$env:UE_ROOT/Engine/Build/BatchFiles/Build.bat" MyProjectEditor Win64 Development "-Project=$Project" -WaitMutex
```

Close the editors that use the same engine first: Live Coding blocks the build.

## Run the tests

The plugin has 214 automation tests. In the editor, open **Tools > Session Frontend >
Automation**, select the `DeepRL` group and run it. From the command line:

```powershell
$Report = Join-Path (Get-Location) 'Saved/Tests/DeepRL'
& "$env:UE_ROOT/Engine/Binaries/Win64/UnrealEditor-Cmd.exe" $Project -unattended -nop4 -NullRHI -RenderOffScreen -nosplash '-ExecCmds=Automation RunTests DeepRL' '-TestExit=Automation Test Queue Empty' "-ReportExportPath=$Report"
```

Read `index.json` in the report folder: the exit code alone does not prove that every test ran.
The expected result is 0 failures. Some tests succeed with warnings, because they check that bad
input is refused with a message. Three campaign tests are skipped, with a warning, unless the
project contains the author's `CampaignPresets` tables.

## Code

- The runtime module `NativeDeepRL` depends on Core, CoreUObject, Engine, Json and JsonUtilities
  only. Editor code belongs to the test module `NativeDeepRLTests`.
- Learning stays native: networks, gradients, optimizers, replay memories and algorithms are
  written in C++, without a Python or external machine-learning library.
- Blueprint owns the environments, the presentation and the order of the steps. Prefer C++
  functions with explicit inputs and outputs over functions that search for actors or change
  Blueprint variables.
- Write names, comments, log messages and documents in English. `Docs/French` holds French copies of
  the README and of the studies: the English text is the reference.
- Add or update a test when you change an algorithm, a file format or a public function.
- The redirects in `Config/DefaultDeep_Learning_and_Reinforcement_Learning.ini` keep old assets
  loading. Add new ones if you rename something, and never remove the existing ones.

## Blueprint assets

Assets are binary: Git cannot merge two versions of the same `.uasset` or `.umap`.

- Say in an issue which assets you want to change before you start.
- Change and save only these assets. Do not use **Save All**.
- Save them with the oldest engine version that the plugin supports, 5.6 today: an asset saved
  in a newer version does not open in an older one.
- Describe the change in the pull request, with a screenshot of the graph.

## Pull requests

Explain the problem and the solution, and give the engine version, the platform and the test
result. Add a line to the [changelog](CHANGELOG.md) when users will notice the change. Your
contribution is published under the [MIT License](LICENSE.txt).

## Release procedure

For the maintainer:

1. Update `VersionName` in the descriptor and increase `Version`. Update the changelog and the
   [compatibility table](COMPATIBILITY.md) with what was really checked.
2. Build and test in a new project. Run `RunUAT BuildPlugin` for each supported engine, with an
   output folder outside the repository. `Config/FilterPlugin.ini` lists the extra files it keeps.
3. Commit, then create the tag `v<VersionName>`, for example `v1.0.0-beta.1`.
4. Make one ZIP per engine version from its package, in a top folder named `NativeDeepRL` and
   without the `.pdb` files. Test each ZIP in a new Blueprint-only project and in a new C++ project.
5. Publish a GitHub release from this tag, with these ZIPs. Tick **Set as a pre-release** while the
   plugin is in beta.
