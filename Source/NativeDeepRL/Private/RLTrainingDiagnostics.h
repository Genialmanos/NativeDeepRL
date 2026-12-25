// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Experience/RLExperienceTypes.h"

// Internal observation scope. It reads existing training intermediates and owns no
// neural parameters, random stream, replay memory or persistent model state.
class NATIVEDEEPRL_API FRLTrainingDiagnosticsScope
{
public:
    FRLTrainingDiagnosticsScope(bool bEnabled, bool bDistributional, const FRLExperienceBatch& Batch);
    ~FRLTrainingDiagnosticsScope();
    static FRLTrainingDiagnosticsScope* Current();
    static bool IsEnabled();
    static int32 SetEnabledOverride(int32 Value);
    static FString CsvHeader();
    void SetProjectionSample(int32 Index) { ProjectionSample = Index; }
    void ObserveProjection(float Reward, float Discount, bool bTerminal,
        const TArray<float>& NextProbabilities, const TArray<float>& Support);
    void ObserveScalar(int32 Index, float Prediction, float Target, float Weight);
    void ObserveDistribution(int32 Index, const TArray<float>& Prediction,
        const TArray<float>& Target, const TArray<float>& Support, float KL, float Weight);
    FString CsvRow(int64 TrainingCall, int64 Update, int32 MissingPredictions, int32 InvalidTargets) const;

private:
    struct FSample
    {
        float Reward = 0;
        int32 Steps = 1;
        bool bTerminal = false;
        bool bRecorded = false;
        bool bProjectionRecorded = false;
        double Prediction = 0;
        double Target = 0;
        double Weight = 0;
        double KL = 0;
        double Unprojected = 0;
        double LowMass = 0;
        double HighMass = 0;
    };
    bool bActive = false;
    bool bCategorical = false;
    int32 ProjectionSample = INDEX_NONE;
    TArray<FSample> Samples;
    FRLTrainingDiagnosticsScope* Previous = nullptr;
};

class FRLTrainingDiagnosticsOverride
{
public:
    explicit FRLTrainingDiagnosticsOverride(bool bEnabled)
        : Previous(FRLTrainingDiagnosticsScope::SetEnabledOverride(bEnabled ? 1 : 0)) {}
    ~FRLTrainingDiagnosticsOverride() { FRLTrainingDiagnosticsScope::SetEnabledOverride(Previous); }
private:
    int32 Previous;
};
