// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "RLTrainingDiagnostics.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"

namespace
{
    thread_local FRLTrainingDiagnosticsScope* ActiveScope = nullptr;
    thread_local int32 EnabledOverride = -1;
}

FRLTrainingDiagnosticsScope::FRLTrainingDiagnosticsScope(bool bEnabled, bool bDistributional,
    const FRLExperienceBatch& Batch) : bActive(bEnabled), bCategorical(bDistributional), Previous(ActiveScope)
{
    ActiveScope = bActive ? this : nullptr;
    if (bActive)
    {
        Samples.SetNum(Batch.BatchSize);
        for (int32 I = 0; I < Batch.BatchSize; ++I)
        {
            Samples[I].Reward = Batch.Rewards[I];
            Samples[I].Steps = Batch.StepsUsed[I];
            Samples[I].bTerminal = Batch.Terminated[I] != 0;
        }
    }
}

FRLTrainingDiagnosticsScope::~FRLTrainingDiagnosticsScope() { ActiveScope = Previous; }
FRLTrainingDiagnosticsScope* FRLTrainingDiagnosticsScope::Current() { return ActiveScope; }
bool FRLTrainingDiagnosticsScope::IsEnabled()
{
    if (EnabledOverride >= 0) { return EnabledOverride != 0; }
    static const bool bCommandLineEnabled = FParse::Param(FCommandLine::Get(), TEXT("RLTrainingDiagnostics"));
    return bCommandLineEnabled;
}
int32 FRLTrainingDiagnosticsScope::SetEnabledOverride(int32 Value)
{
    const int32 PreviousValue = EnabledOverride; EnabledOverride = Value; return PreviousValue;
}

void FRLTrainingDiagnosticsScope::ObserveProjection(float Reward, float Discount, bool bTerminal,
    const TArray<float>& NextProbabilities, const TArray<float>& Support)
{
    if (!Samples.IsValidIndex(ProjectionSample) || Support.Num() < 2) { return; }
    FSample& S = Samples[ProjectionSample]; S.bProjectionRecorded = true;
    if (bTerminal)
    {
        S.Unprojected = Reward;
        S.LowMass = Reward < Support[0] ? 1.0 : 0.0;
        S.HighMass = Reward > Support.Last() ? 1.0 : 0.0;
    }
    else if (NextProbabilities.Num() == Support.Num())
    {
        for (int32 I = 0; I < Support.Num(); ++I)
        {
            const float Unprojected = Reward + Discount * Support[I];
            const double Mass = NextProbabilities[I];
            S.Unprojected += Mass * Unprojected;
            S.LowMass += Unprojected < Support[0] ? Mass : 0.0;
            S.HighMass += Unprojected > Support.Last() ? Mass : 0.0;
        }
    }
}

void FRLTrainingDiagnosticsScope::ObserveScalar(int32 Index, float Prediction, float Target, float Weight)
{
    if (!Samples.IsValidIndex(Index)) { return; }
    FSample& S = Samples[Index]; S.bRecorded = true; S.Prediction = Prediction; S.Target = Target; S.Weight = Weight;
}

void FRLTrainingDiagnosticsScope::ObserveDistribution(int32 Index, const TArray<float>& Prediction,
    const TArray<float>& Target, const TArray<float>& Support, float KL, float Weight)
{
    if (!Samples.IsValidIndex(Index) || Prediction.Num() != Support.Num() || Target.Num() != Support.Num()) { return; }
    FSample& S = Samples[Index]; S.bRecorded = true; S.KL = KL; S.Weight = Weight;
    for (int32 I = 0; I < Support.Num(); ++I)
    {
        S.Prediction += static_cast<double>(Prediction[I]) * Support[I];
        S.Target += static_cast<double>(Target[I]) * Support[I];
    }
}

FString FRLTrainingDiagnosticsScope::CsvHeader()
{
    return TEXT("TrainingCall,Update,Distributional,BatchSize,ObservedSamples,RewardMean,NStepsMean,TerminalFraction,WeightMean,SelectedQMean,SelectedQMin,SelectedQMax,TargetMean,TargetMin,TargetMax,ResidualMean,MeanAbsResidual,ResidualMin,ResidualMax,MeanKL,MaxKL,UnprojectedTargetMean,LowClippedMassMean,HighClippedMassMean,ProjectionShiftMean,MeanAbsProjectionShift,TerminalMeanAbsResidual,NonterminalMeanAbsResidual,SkippedSamples,MissingPredictions,InvalidTargets\n");
}

FString FRLTrainingDiagnosticsScope::CsvRow(int64 TrainingCall, int64 Update,
    int32 MissingPredictions, int32 InvalidTargets) const
{
    if (!bActive || Samples.IsEmpty()) { return FString(); }
    double Reward = 0, Steps = 0, Terminals = 0, Weight = 0, Q = 0, Target = 0, Residual = 0, AbsResidual = 0;
    double MinQ = TNumericLimits<double>::Max(), MaxQ = TNumericLimits<double>::Lowest();
    double MinTarget = MinQ, MaxTarget = MaxQ, MinResidual = MinQ, MaxResidual = MaxQ;
    double KL = 0, MaxKL = 0, Unprojected = 0, LowMass = 0, HighMass = 0, Shift = 0, AbsShift = 0;
    double TerminalAbsResidual = 0, NonterminalAbsResidual = 0;
    int32 Observed = 0, Projected = 0, TerminalObserved = 0, NonterminalObserved = 0;
    for (const FSample& S : Samples)
    {
        Reward += S.Reward; Steps += S.Steps; Terminals += S.bTerminal ? 1 : 0;
        if (!S.bRecorded) { continue; }
        ++Observed; Weight += S.Weight; Q += S.Prediction; Target += S.Target;
        const double Error = S.Target - S.Prediction; Residual += Error; AbsResidual += FMath::Abs(Error);
        MinQ = FMath::Min(MinQ, S.Prediction); MaxQ = FMath::Max(MaxQ, S.Prediction);
        MinTarget = FMath::Min(MinTarget, S.Target); MaxTarget = FMath::Max(MaxTarget, S.Target);
        MinResidual = FMath::Min(MinResidual, Error); MaxResidual = FMath::Max(MaxResidual, Error);
        KL += S.KL; MaxKL = FMath::Max(MaxKL, S.KL);
        if (S.bTerminal) { ++TerminalObserved; TerminalAbsResidual += FMath::Abs(Error); }
        else { ++NonterminalObserved; NonterminalAbsResidual += FMath::Abs(Error); }
        if (S.bProjectionRecorded)
        {
            ++Projected; Unprojected += S.Unprojected; LowMass += S.LowMass; HighMass += S.HighMass;
            const double Difference = S.Target - S.Unprojected; Shift += Difference; AbsShift += FMath::Abs(Difference);
        }
    }
    const double N = FMath::Max(Observed, 1), Count = Samples.Num(), ProjectionCount = FMath::Max(Projected, 1);
    if (Observed == 0) { MinQ = MaxQ = MinTarget = MaxTarget = MinResidual = MaxResidual = 0; }
    TArray<FString> Fields = { FString::Printf(TEXT("%lld"), TrainingCall), FString::Printf(TEXT("%lld"), Update),
        FString::FromInt(bCategorical ? 1 : 0), FString::FromInt(Samples.Num()), FString::FromInt(Observed) };
    const double Values[] = { Reward / Count, Steps / Count, Terminals / Count, Weight / N,
        Q / N, MinQ, MaxQ, Target / N, MinTarget, MaxTarget, Residual / N, AbsResidual / N,
        MinResidual, MaxResidual, KL / N, MaxKL, Unprojected / ProjectionCount, LowMass / ProjectionCount,
        HighMass / ProjectionCount, Shift / ProjectionCount, AbsShift / ProjectionCount,
        TerminalAbsResidual / FMath::Max(TerminalObserved, 1), NonterminalAbsResidual / FMath::Max(NonterminalObserved, 1) };
    for (const double Value : Values) { Fields.Add(FString::Printf(TEXT("%.9g"), Value)); }
    Fields.Add(FString::FromInt(Samples.Num() - Observed)); Fields.Add(FString::FromInt(MissingPredictions));
    Fields.Add(FString::FromInt(InvalidTargets));
    return FString::Join(Fields, TEXT(",")) + TEXT("\n");
}
