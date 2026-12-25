// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS
#include "DeepQLearningAgent.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
#include "../../../NativeDeepRL/Private/RLTrainingDiagnostics.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FTrainingDiagnosticsIsolation,
    "DeepRL.Diagnostics.TrainingIsolation", EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FTrainingDiagnosticsIsolation::RunTest(const FString& Parameters)
{
    const FString Root = TEXT("Tests/TrainingDiagnostics/") + FGuid::NewGuid().ToString(EGuidFormats::Digits);
    for (int32 Variant = 0; Variant < 6; ++Variant)
    {
        UDeepQLearningAgent* Control = NewObject<UDeepQLearningAgent>(GetTransientPackage());
        UDeepQLearningAgent* Observed = NewObject<UDeepQLearningAgent>(GetTransientPackage());
        const int32 NSteps = Variant == 2 ? 3 : Variant >= 3 ? Variant - 2 : 1;
        for (UDeepQLearningAgent* Agent : { Control, Observed })
        {
            Agent->SetRandomSeed(1111);
            Agent->ConfigureRainbow(Variant >= 3, Variant >= 3, Variant == 1 || Variant >= 3,
                Variant >= 3, NSteps, Variant >= 3, .6f, .4f, .0001f, .5f, 51, -20, 20);
            Agent->InitializeAgent({4, 8, 4}, {ENNActivationFunction::ReLU, ENNActivationFunction::Linear},
                ENNOptimizer::Adam, .001f, .99f, 1.f, .05f, .9995f, 8, 128, 11, 8,
                ENNWeightInit::He, ENNLossType::Huber_loss, 1.f, 0.f, true, -20.f, 20.f);
        }
        Control->SetExperimentName(FString::Printf(TEXT("DiagnosticsControl_%s_%d"), *Root.Right(32), Variant), false);
        Observed->SetExperimentName(FString::Printf(TEXT("DiagnosticsObserved_%s_%d"), *Root.Right(32), Variant), false);
        for (int32 Step = 0; Step < 256; ++Step)
        {
            const TArray<float> State = {float(Step % 7) / 7.f, float(Step % 11) / 11.f, -.25f, .4f};
            const TArray<float> Next = {float((Step + 1) % 7) / 7.f, float((Step + 1) % 11) / 11.f, -.25f, .4f};
            TArray<float> QControl, QObserved;
            const int32 A = Control->SelectAction(State, QControl);
            const int32 B = Observed->SelectAction(State, QObserved);
            if (!TestEqual(TEXT("Diagnostic recording preserves selected actions"), A, B)
                || !TestTrue(TEXT("Diagnostic recording preserves every action value"), QControl == QObserved)) { return false; }
            const bool bDone = Step % 17 == 16;
            const float Reward = bDone ? -1.f : float(Step % 3) * .1f;
            Control->StoreTransition(State, A, Reward, Next, bDone);
            Observed->StoreTransition(State, B, Reward, Next, bDone);
            bool ResultControl, ResultObserved;
            { FRLTrainingDiagnosticsOverride Override(false); ResultControl = Control->TrainAgent(); }
            { FRLTrainingDiagnosticsOverride Override(true); ResultObserved = Observed->TrainAgent(); }
            if (!TestEqual(TEXT("Diagnostic recording preserves update scheduling"), ResultControl, ResultObserved)) { return false; }
            Control->UpdateEpsilon(); Observed->UpdateEpsilon();
            if (Step % 31 == 30) { Control->NotifyEpisodeEnd(); Observed->NotifyEpisodeEnd(); }
        }
        Control->NotifyEpisodeEnd(); Observed->NotifyEpisodeEnd();
        const FString ControlPath = Root / FString::Printf(TEXT("Control%d.bin"), Variant);
        const FString ObservedPath = Root / FString::Printf(TEXT("Observed%d.bin"), Variant);
        if (!TestTrue(TEXT("Control model saved"), Control->SaveAgent(ControlPath))
            || !TestTrue(TEXT("Observed model saved"), Observed->SaveAgent(ObservedPath))) { return false; }
        for (const FString& Suffix : {FString(), FString(TEXT(".replay"))})
        {
            TArray<uint8> ControlBytes, ObservedBytes;
            FFileHelper::LoadFileToArray(ControlBytes, *(FPaths::ProjectSavedDir() / TEXT("Models") / (ControlPath + Suffix)));
            FFileHelper::LoadFileToArray(ObservedBytes, *(FPaths::ProjectSavedDir() / TEXT("Models") / (ObservedPath + Suffix)));
            if (!TestTrue(TEXT("Model, optimizer and circular replay bytes are identical"), !ControlBytes.IsEmpty() && ControlBytes == ObservedBytes)) { return false; }
        }
        const FString TracePath = FPaths::ProjectSavedDir() / TEXT("Logs/TrainingDiagnostics") / (Observed->GetExperimentRunName() + TEXT(".csv"));
        FString Trace; TestTrue(TEXT("Diagnostic CSV written"), FFileHelper::LoadFileToString(Trace, *TracePath));
        TArray<FString> Lines; Trace.ParseIntoArrayLines(Lines);
        TestTrue(TEXT("Diagnostic CSV contains all successful updates"), Lines.Num() > 200);
        TestTrue(TEXT("Explicit residual and KL columns"), Trace.StartsWith(FRLTrainingDiagnosticsScope::CsvHeader()));
        const FString ControlTrace = FPaths::ProjectSavedDir() / TEXT("Logs/TrainingDiagnostics") / (Control->GetExperimentRunName() + TEXT(".csv"));
        TestFalse(TEXT("Disabled diagnostics create no file"), IFileManager::Get().FileExists(*ControlTrace));
    }
    return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FTrainingDiagnosticsProjection,
    "DeepRL.Diagnostics.ProjectionMetrics", EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FTrainingDiagnosticsProjection::RunTest(const FString& Parameters)
{
    const TArray<float> Support = {-1.f, 0.f, 1.f};
    FRLExperienceBatch Batch;
    Batch.BatchSize = 1; Batch.Rewards = {1.f}; Batch.StepsUsed = {3}; Batch.Terminated = {0};
    FRLTrainingDiagnosticsScope Scope(true, true, Batch); Scope.SetProjectionSample(0);
    const TArray<float> NextProbabilities = {0.f, 0.f, 1.f};
    const TArray<float> Projected = UDeepQLearningAgent::ProjectCategoricalDistribution(1.f, 1.f, false, NextProbabilities, Support);
    Scope.ObserveDistribution(0, {0.f, 1.f, 0.f}, Projected, Support, 2.f, 1.f);
    TArray<FString> Columns, Values;
    FRLTrainingDiagnosticsScope::CsvHeader().TrimStartAndEnd().ParseIntoArray(Columns, TEXT(","));
    Scope.CsvRow(1, 1, 0, 0).TrimStartAndEnd().ParseIntoArray(Values, TEXT(","));
    if (!TestEqual(TEXT("CSV field count"), Values.Num(), Columns.Num())) { return false; }
    const auto Value = [&](const TCHAR* Key) { return FCString::Atod(*Values[Columns.IndexOfByKey(FString(Key))]); };
    TestEqual(TEXT("Overflow retains full probability mass"), Value(TEXT("HighClippedMassMean")), 1.0);
    TestEqual(TEXT("Unprojected mean"), Value(TEXT("UnprojectedTargetMean")), 2.0);
    TestEqual(TEXT("Projection shift"), Value(TEXT("ProjectionShiftMean")), -1.0);
    TestEqual(TEXT("Expected-value residual is distinct from KL"), Value(TEXT("ResidualMean")), 1.0);
    TestEqual(TEXT("KL retains its own column"), Value(TEXT("MeanKL")), 2.0);
    return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FTrainingDiagnosticsNStepHorizon,
    "DeepRL.Diagnostics.AgentSamplesConfiguredNStepHorizon", EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FTrainingDiagnosticsNStepHorizon::RunTest(const FString& Parameters)
{
    // The recorded NStepsMean shows which horizon TrainAgent asked the replay store for.
    const FString Run = TEXT("NStepHorizon_") + FGuid::NewGuid().ToString(EGuidFormats::Digits).Left(12);
    TArray<double> Means;
    for (const int32 Horizon : { 1, 3 })
    {
        UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
        Agent->SetRandomSeed(3);
        Agent->ConfigureRainbow(false, false, false, false, Horizon, false);
        Agent->InitializeAgent({ 1, 8, 2 }, { ENNActivationFunction::ReLU, ENNActivationFunction::Linear }, ENNOptimizer::Adam,
            .001f, .9f, 1.f, .1f, .99f, 8, 128, 10, 8);
        const FString Name = Run + FString::Printf(TEXT("_%d"), Horizon);
        Agent->SetExperimentName(Name, false);
        for (int32 Step = 0; Step < 60; ++Step)
        {
            Agent->StoreTransition({float(Step % 30) / 30.f}, Step % 2, .1f, {float(Step % 30 + 1) / 30.f}, Step % 30 == 29);
        }
        {
            FRLTrainingDiagnosticsOverride Override(true);
            for (int32 Step = 0; Step < 5; ++Step) { Agent->TrainAgent(); }
        }
        Agent->SaveAgent(TEXT("Tests/NStepHorizon/") + Name + TEXT(".bin")); // flushes the diagnostics buffer
        FString Csv;
        if (!TestTrue(TEXT("Diagnostics file exists"), FFileHelper::LoadFileToString(Csv, *(FPaths::ProjectSavedDir() / TEXT("Logs/TrainingDiagnostics") / (Name + TEXT(".csv"))))))
        {
            return false;
        }
        TArray<FString> Lines, Columns;
        Csv.ParseIntoArrayLines(Lines);
        if (!TestTrue(TEXT("Diagnostics have rows"), Lines.Num() > 1)) { return false; }
        Lines[0].ParseIntoArray(Columns, TEXT(","));
        const int32 Column = Columns.IndexOfByKey(FString(TEXT("NStepsMean")));
        double Sum = 0;
        for (int32 Line = 1; Line < Lines.Num(); ++Line)
        {
            TArray<FString> Values;
            Lines[Line].ParseIntoArray(Values, TEXT(","));
            Sum += FCString::Atod(*Values[Column]);
        }
        Means.Add(Sum / (Lines.Num() - 1));
    }
    TestEqual(TEXT("A one-step agent samples one-step rows"), Means[0], 1.0, 1.e-6);
    TestTrue(TEXT("A three-step agent samples multi-step rows"), Means[1] > 2.5);
    return true;
}


IMPLEMENT_SIMPLE_AUTOMATION_TEST(FTrainingDiagnosticsPrioritizedWeights,
    "DeepRL.Diagnostics.PrioritizedImportanceWeightsReachTheUpdate", EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FTrainingDiagnosticsPrioritizedWeights::RunTest(const FString& Parameters)
{
    // After the first update the priorities are skewed, so the importance weights of later batches fall below one.
    // WeightMean is the mean of the weights the network update received.
    const FString Name = TEXT("PerWeights_") + FGuid::NewGuid().ToString(EGuidFormats::Digits).Left(12);
    UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
    Agent->SetRandomSeed(9);
    Agent->ConfigureRainbow(false, false, false, false, 1, true, 1.0f, 1.0f, 0.0f);
    Agent->InitializeAgent({ 1, 8, 2 }, { ENNActivationFunction::ReLU, ENNActivationFunction::Linear }, ENNOptimizer::Adam,
        .01f, .9f, 1.f, .1f, .99f, 8, 128, 10, 8);
    Agent->SetExperimentName(Name, false);
    for (int32 Step = 0; Step < 60; ++Step)
    {
        Agent->StoreTransition({float(Step % 30) / 30.f}, Step % 2, float(Step % 7), {float(Step % 30 + 1) / 30.f}, Step % 30 == 29);
    }
    {
        FRLTrainingDiagnosticsOverride Override(true);
        for (int32 Step = 0; Step < 12; ++Step) { Agent->TrainAgent(); }
    }
    Agent->SaveAgent(TEXT("Tests/PerWeights/") + Name + TEXT(".bin")); // flushes the diagnostics buffer
    FString Csv;
    if (!TestTrue(TEXT("Diagnostics file exists"), FFileHelper::LoadFileToString(Csv, *(FPaths::ProjectSavedDir() / TEXT("Logs/TrainingDiagnostics") / (Name + TEXT(".csv"))))))
    {
        return false;
    }
    TArray<FString> Lines, Columns;
    Csv.ParseIntoArrayLines(Lines);
    if (!TestTrue(TEXT("Diagnostics have rows"), Lines.Num() > 2)) { return false; }
    Lines[0].ParseIntoArray(Columns, TEXT(","));
    const int32 Column = Columns.IndexOfByKey(FString(TEXT("WeightMean")));
    double Lowest = 1.0;
    for (int32 Line = 1; Line < Lines.Num(); ++Line)
    {
        TArray<FString> Values;
        Lines[Line].ParseIntoArray(Values, TEXT(","));
        Lowest = FMath::Min(Lowest, FCString::Atod(*Values[Column]));
    }
    TestTrue(TEXT("Some batch trained with importance weights below one"), Lowest < 0.999);
    TestTrue(TEXT("Weights stay positive"), Lowest > 0.0);
    return true;
}

#endif
