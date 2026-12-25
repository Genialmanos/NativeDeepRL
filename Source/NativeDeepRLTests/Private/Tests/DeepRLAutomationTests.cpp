// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

// Deep Learning & Reinforcement Learning plugin automation tests.
// Run from Session Frontend -> Automation -> "DeepRL", or from the command line.
// UnrealEditor-Cmd.exe <projet> -ExecCmds="Automation RunTests DeepRL" -TestExit="Automation Test Queue Empty" -unattended

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "UNeuralNetwork.h"
#include "IO/RLCheckpointFormat.h"
#include "DeepQLearningAgent.h"
#include "DDPGAgent.h"
#include "TD3Agent.h"
#include "SACAgent.h"
#include "ReplayBuffer.h"
#include "RLConfigFunctionLibrary.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"
#include "Serialization/BufferArchive.h"
#include "Serialization/MemoryReader.h"

#include <limits>

namespace DeepRLTestHelpers
{
	UNeuralNetwork* MakeNetwork(const TArray<int32>& LayerSizes, const TArray<ENNActivationFunction>& Activations,
		ENNOptimizer Optimizer, ENNWeightInit WeightInit, ENNLossType LossType, float ClippingValue)
	{
		UNeuralNetwork* Network = NewObject<UNeuralNetwork>(GetTransientPackage());
		Network->CreateNeuralNetwork(LayerSizes.Num(), LayerSizes, Activations, Optimizer, WeightInit, LossType, ClippingValue);
		return Network;
	}

	UNeuralNetwork* MakeNoisyNetwork(const TArray<int32>& LayerSizes, const TArray<ENNActivationFunction>& Activations,
		ENNOptimizer Optimizer = ENNOptimizer::Adam, bool bDueling = false, float Sigma0 = 0.5f)
	{
		UNeuralNetwork* Network = NewObject<UNeuralNetwork>(GetTransientPackage());
		Network->CreateNeuralNetworkEx(LayerSizes.Num(), LayerSizes, Activations, Optimizer,
			ENNWeightInit::He, ENNLossType::Huber_loss, 1.0f, bDueling, /*bNoisy*/ true, Sigma0);
		return Network;
	}
}

// Huber loss must bound update magnitude, unlike the unclipped mode.
// For a linear 1->1 SGD network at x=1, a delta-clamped error yields a predictable step.
// |delta prediction| = LR * delta * (x^2 + 1) = 0.1 * 1 * 2 = 0.2 exactement.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLHuberLossTest,
	"DeepRL.NeuralNetwork.HuberLossBoundsUpdate",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLHuberLossTest::RunTest(const FString& Parameters)
{
	const TArray<int32> LayerSizes = { 1, 1 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::Linear };
	const TArray<float> Input = { 1.0f };
	const TArray<float> FarTarget = { 1000.0f };
	const float LearningRate = 0.1f;
	const float BoundedStep = 0.2f + UE_KINDA_SMALL_NUMBER;

	UNeuralNetwork* HuberNet = DeepRLTestHelpers::MakeNetwork(LayerSizes, Activations,
		ENNOptimizer::SGD, ENNWeightInit::Uniform, ENNLossType::Huber_loss, 1.0f);
	TArray<float> Before = HuberNet->Predict(Input);
	if (!TestEqual(TEXT("Huber net predicts one value"), Before.Num(), 1))
	{
		return false;
	}
	HuberNet->Backpropagate(Input, FarTarget, LearningRate);
	TArray<float> After = HuberNet->Predict(Input);
	if (!TestEqual(TEXT("Huber net still predicts one value"), After.Num(), 1))
	{
		return false;
	}
	TestTrue(TEXT("Huber update moves the prediction toward the target"), After[0] > Before[0]);
	TestTrue(TEXT("Huber update magnitude is bounded"), FMath::Abs(After[0] - Before[0]) <= BoundedStep);

	// Historical per-parameter gradient clipping must remain bounded as well.
	UNeuralNetwork* ClipNet = DeepRLTestHelpers::MakeNetwork(LayerSizes, Activations,
		ENNOptimizer::SGD, ENNWeightInit::Uniform, ENNLossType::Gradient_clipping, 1.0f);
	TArray<float> BeforeClip = ClipNet->Predict(Input);
	if (!TestEqual(TEXT("Clip net predicts one value"), BeforeClip.Num(), 1))
	{
		return false;
	}
	ClipNet->Backpropagate(Input, FarTarget, LearningRate);
	TArray<float> AfterClip = ClipNet->Predict(Input);
	if (!TestEqual(TEXT("Clip net still predicts one value"), AfterClip.Num(), 1))
	{
		return false;
	}
	TestTrue(TEXT("Gradient clipping update magnitude is bounded"), FMath::Abs(AfterClip[0] - BeforeClip[0]) <= BoundedStep);

	// The same unclipped error produces a much larger step and detects a silent Huber no-op.
	UNeuralNetwork* NoClipNet = DeepRLTestHelpers::MakeNetwork(LayerSizes, Activations,
		ENNOptimizer::SGD, ENNWeightInit::Uniform, ENNLossType::No_clipping, 1.0f);
	TArray<float> BeforeRaw = NoClipNet->Predict(Input);
	if (!TestEqual(TEXT("No-clipping net predicts one value"), BeforeRaw.Num(), 1))
	{
		return false;
	}
	NoClipNet->Backpropagate(Input, FarTarget, LearningRate);
	TArray<float> AfterRaw = NoClipNet->Predict(Input);
	if (!TestEqual(TEXT("No-clipping net still predicts one value"), AfterRaw.Num(), 1))
	{
		return false;
	}
	TestTrue(TEXT("Without clipping the update is much larger"), FMath::Abs(AfterRaw[0] - BeforeRaw[0]) > 10.0f);

	return true;
}

// Backpropagate must reject invalid inputs without modifying parameters.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLBackpropValidationTest,
	"DeepRL.NeuralNetwork.BackpropagateRejectsInvalidData",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLBackpropValidationTest::RunTest(const FString& Parameters)
{
	AddExpectedError(TEXT("Backpropagate: Input size mismatch"), EAutomationExpectedErrorFlags::Contains, 1);
	AddExpectedError(TEXT("Backpropagate: ExpectedOutput contains NaN or Inf"), EAutomationExpectedErrorFlags::Contains, 1);
	AddExpectedError(TEXT("Backpropagate: Input contains NaN or Inf"), EAutomationExpectedErrorFlags::Contains, 1);

	const TArray<int32> LayerSizes = { 2, 3, 2 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::ReLU, ENNActivationFunction::Linear };
	UNeuralNetwork* Network = DeepRLTestHelpers::MakeNetwork(LayerSizes, Activations,
		ENNOptimizer::Adam, ENNWeightInit::He, ENNLossType::Huber_loss, 1.0f);

	const TArray<float> ValidInput = { 0.5f, -0.5f };
	const TArray<float> Reference = Network->Predict(ValidInput);
	if (!TestEqual(TEXT("Network predicts two values"), Reference.Num(), 2))
	{
		return false;
	}

	const float NaN = std::numeric_limits<float>::quiet_NaN();

	// Reject the wrong input size before the internal memcpy.
	Network->Backpropagate({ 1.0f, 2.0f, 3.0f }, { 0.0f, 0.0f }, 0.1f);
	// Reject a non-finite target.
	Network->Backpropagate(ValidInput, { NaN, 0.0f }, 0.1f);
	// Reject a non-finite input.
	Network->Backpropagate({ NaN, 0.0f }, { 0.0f, 0.0f }, 0.1f);

	const TArray<float> AfterInvalid = Network->Predict(ValidInput);
	if (!TestEqual(TEXT("Network output count unchanged"), AfterInvalid.Num(), 2))
	{
		return false;
	}
	TestEqual(TEXT("Weights unchanged after invalid samples (output 0)"), AfterInvalid[0], Reference[0]);
	TestEqual(TEXT("Weights unchanged after invalid samples (output 1)"), AfterInvalid[1], Reference[1]);
	return true;
}

// Save/load must preserve predictions, training state, and experiment metadata.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLSaveLoadRoundtripTest,
	"DeepRL.NeuralNetwork.SaveLoadRoundtrip",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLSaveLoadRoundtripTest::RunTest(const FString& Parameters)
{
	const TArray<int32> LayerSizes = { 3, 4, 2 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::ReLU, ENNActivationFunction::Linear };
	UNeuralNetwork* Source = DeepRLTestHelpers::MakeNetwork(LayerSizes, Activations,
		ENNOptimizer::Adam, ENNWeightInit::Xavier, ENNLossType::Huber_loss, 1.0f);

	// Create non-trivial optimizer state before saving.
	const TArray<float> Input = { 0.1f, -0.2f, 0.3f };
	const TArray<float> Target = { 0.5f, -0.5f };
	Source->Backpropagate(Input, Target, 0.01f);
	Source->Backpropagate(Input, Target, 0.01f);

	const TArray<float> ExpectedPrediction = Source->Predict(Input);
	if (!TestEqual(TEXT("Source predicts two values"), ExpectedPrediction.Num(), 2))
	{
		return false;
	}

	const FString RelativePath = TEXT("Tests/DeepRL_Roundtrip.model");
	if (!TestTrue(TEXT("SaveModel succeeds"), Source->SaveModel(RelativePath)))
	{
		return false;
	}

	UNeuralNetwork* Loaded = NewObject<UNeuralNetwork>(GetTransientPackage());
	const bool bLoaded = Loaded->LoadModel(RelativePath);

	const FString FullPath = FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() + TEXT("Models/") + RelativePath);
	IFileManager::Get().Delete(*FullPath, false, true, true);

	if (!TestTrue(TEXT("LoadModel succeeds"), bLoaded))
	{
		return false;
	}

	// Re-save the loaded model and inspect its stored metadata to prove that weight initialization
	// survived the load rather than falling back to He.
	const FString ResavedRelativePath = TEXT("Tests/DeepRL_Roundtrip_Resaved.model");
	if (!TestTrue(TEXT("Loaded model can be saved again"), Loaded->SaveModel(ResavedRelativePath)))
	{
		return false;
	}
	const FString ResavedFullPath = FPaths::ConvertRelativePathToFull(
		FPaths::ProjectSavedDir() + TEXT("Models/") + ResavedRelativePath);
	TArray<uint8> ResavedData;
	if (!TestTrue(TEXT("Resaved model can be read"), FFileHelper::LoadFileToArray(ResavedData, *ResavedFullPath)))
	{
		return false;
	}
	FRLNetworkCheckpointData SavedMetadata;
	FString ParseError;
	const bool bParsed = RLCheckpointFormat::Parse(ResavedData, SavedMetadata, ParseError);
	IFileManager::Get().Delete(*ResavedFullPath, false, true, true);
	TestTrue(TEXT("Resaved model parses"), bParsed);
	TestEqual(TEXT("Roundtrip uses model format v7"), SavedMetadata.FormatVersion, 7);
	TestEqual(TEXT("Weight initialization metadata survives roundtrip"),
		static_cast<uint8>(SavedMetadata.WeightInitialization), static_cast<uint8>(ENNWeightInit::Xavier));

	const TArray<float> LoadedPrediction = Loaded->Predict(Input);
	if (!TestEqual(TEXT("Loaded net predicts two values"), LoadedPrediction.Num(), 2))
	{
		return false;
	}
	TestEqual(TEXT("Prediction identical after roundtrip (output 0)"), LoadedPrediction[0], ExpectedPrediction[0]);
	TestEqual(TEXT("Prediction identical after roundtrip (output 1)"), LoadedPrediction[1], ExpectedPrediction[1]);

	// The loaded network must continue training with restored caches and optimizer state.
	Loaded->Backpropagate(Input, Target, 0.01f);
	const TArray<float> AfterTraining = Loaded->Predict(Input);
	TestEqual(TEXT("Loaded network still trains"), AfterTraining.Num(), 2);
	return true;
}

// StoreTransition rejects corrupted transitions while valid samples remain trainable.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLAgentValidationTest,
	"DeepRL.Agent.StoreTransitionValidationAndTraining",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLAgentValidationTest::RunTest(const FString& Parameters)
{
	AddExpectedError(TEXT("StoreTransition: Non-finite reward"), EAutomationExpectedErrorFlags::Contains, 1);
	AddExpectedError(TEXT("StoreTransition: Action index"), EAutomationExpectedErrorFlags::Contains, 2);
	AddExpectedError(TEXT("StoreTransition: State/NextState size mismatch"), EAutomationExpectedErrorFlags::Contains, 1);

	UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
	const TArray<int32> LayerSizes = { 2, 8, 3 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::ReLU, ENNActivationFunction::Linear };
	Agent->InitializeAgent(LayerSizes, Activations, ENNOptimizer::Adam,
		/*LearningRate*/ 0.001f, /*Gamma*/ 0.99f,
		/*EpsilonStart*/ 1.0f, /*EpsilonEnd*/ 0.1f, /*EpsilonDecay*/ 0.99f,
		/*BatchSize*/ 8, /*ReplayBufferSize*/ 128, /*TargetUpdateFrequency*/ 10, /*MinExperienceToTrain*/ 8,
		ENNWeightInit::He, ENNLossType::Huber_loss, /*GradientClipping*/ 1.0f, /*Tau*/ 0.005f,
		/*UseRewardClipping*/ false, /*RewardClipMin*/ -1.0f, /*RewardClipMax*/ 1.0f);

	const TArray<float> StateA = { 0.0f, 0.0f };
	const TArray<float> StateB = { 1.0f, 0.0f };
	const float NaN = std::numeric_limits<float>::quiet_NaN();

	Agent->StoreTransition(StateA, 0, 1.0f, StateB, false);
	TestEqual(TEXT("Valid transition stored"), Agent->GetReplayBufferSize(), 1);

	Agent->StoreTransition(StateA, 0, NaN, StateB, false);
	TestEqual(TEXT("NaN reward rejected"), Agent->GetReplayBufferSize(), 1);

	Agent->StoreTransition(StateA, 5, 1.0f, StateB, false);
	TestEqual(TEXT("Out-of-range action rejected"), Agent->GetReplayBufferSize(), 1);

	Agent->StoreTransition(StateA, -1, 1.0f, StateB, false);
	TestEqual(TEXT("Negative action rejected"), Agent->GetReplayBufferSize(), 1);

	Agent->StoreTransition({ 0.0f, 0.0f, 0.0f }, 0, 1.0f, StateB, false);
	TestEqual(TEXT("Wrong state size rejected"), Agent->GetReplayBufferSize(), 1);

	for (int32 i = 0; i < 16; ++i)
	{
		Agent->StoreTransition(StateA, i % 3, (i % 2 == 0) ? 1.0f : -1.0f, StateB, (i % 4) == 3);
	}
	TestEqual(TEXT("All valid transitions stored"), Agent->GetReplayBufferSize(), 17);

	TArray<float> QValues;
	const int32 ChosenAction = Agent->SelectAction(StateA, QValues);
	TestTrue(TEXT("SelectAction returns a valid action index"), ChosenAction >= 0 && ChosenAction < 3);
	TestEqual(TEXT("SelectAction exposes one value per action"), QValues.Num(), 3);

	TestTrue(TEXT("TrainAgent performs a training step"), Agent->TrainAgent());

	const float EpsilonBefore = Agent->GetEpsilon();
	Agent->UpdateEpsilon();
	TestTrue(TEXT("Epsilon decays"), Agent->GetEpsilon() < EpsilonBefore);

	return true;
}

// TrainOnQBatch targets only selected actions, averages once, returns TD errors, and applies IS weights.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLTrainOnQBatchTest,
	"DeepRL.NeuralNetwork.TrainOnQBatchTargetedAndAveraged",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLTrainOnQBatchTest::RunTest(const FString& Parameters)
{
	AddExpectedError(TEXT("TrainOnQBatch: Batch arrays size mismatch"), EAutomationExpectedErrorFlags::Contains, 1);

	// A linear 1->2 network has no shared output parameters, so untargeted output stays unchanged.
	const TArray<int32> LayerSizes = { 1, 2 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::Linear };
	UNeuralNetwork* Network = DeepRLTestHelpers::MakeNetwork(LayerSizes, Activations,
		ENNOptimizer::SGD, ENNWeightInit::Uniform, ENNLossType::Huber_loss, 1.0f);

	const TArray<float> Input = { 1.0f };
	const TArray<float> Before = Network->Predict(Input);
	if (!TestEqual(TEXT("Network predicts two values"), Before.Num(), 2))
	{
		return false;
	}

	// Use two identical samples targeting action zero.
	const TArray<TArray<float>> States = { { 1.0f }, { 1.0f } };
	const TArray<int32> Actions = { 0, 0 };
	const TArray<float> Targets = { 1000.0f, 1000.0f };
	const TArray<float> NoWeights;
	const TArray<float> TDErrors = Network->TrainOnQBatch(States, Actions, Targets, NoWeights, 0.1f);

	if (!TestEqual(TEXT("One TD-error per sample"), TDErrors.Num(), 2))
	{
		return false;
	}
	// Identical TD errors prove parameters do not move during the batch.
	TestEqual(TEXT("TD-error matches target - prediction"), TDErrors[0], 1000.0f - Before[0], 1.e-3f);
	TestEqual(TEXT("TD-errors identical within the batch (no mid-batch update)"), TDErrors[0], TDErrors[1], 0.0f);

	const TArray<float> After = Network->Predict(Input);
	if (!TestEqual(TEXT("Network still predicts two values"), After.Num(), 2))
	{
		return false;
	}
	// The untargeted output remains exactly unchanged.
	TestEqual(TEXT("Untouched action output is bit-identical"), After[1], Before[1], 0.0f);
	// Batch averaging matches one sample; Huber bounds the expected step to 0.2.
	TestTrue(TEXT("Trained action output moves toward the target"), After[0] > Before[0]);
	TestEqual(TEXT("Update equals one averaged optimizer step"), After[0] - Before[0], 0.2f, 1.e-3f);

	// IS weight 0.5 halves the step; zero prevents updates while still reporting TD error.
	UNeuralNetwork* WeightedNet = DeepRLTestHelpers::MakeNetwork(LayerSizes, Activations,
		ENNOptimizer::SGD, ENNWeightInit::Uniform, ENNLossType::Huber_loss, 1.0f);
	const TArray<float> WBefore = WeightedNet->Predict(Input);
	const TArray<float> HalfWeight = { 0.5f };
	WeightedNet->TrainOnQBatch({ { 1.0f } }, { 0 }, { 1000.0f }, HalfWeight, 0.1f);
	const TArray<float> WAfter = WeightedNet->Predict(Input);
	TestEqual(TEXT("IS weight 0.5 halves the update"), WAfter[0] - WBefore[0], 0.1f, 1.e-3f);

	const TArray<float> ZeroWeight = { 0.0f };
	const TArray<float> ZeroTD = WeightedNet->TrainOnQBatch({ { 1.0f } }, { 0 }, { 1000.0f }, ZeroWeight, 0.1f);
	const TArray<float> WAfterZero = WeightedNet->Predict(Input);
	TestEqual(TEXT("IS weight 0 leaves the network unchanged"), WAfterZero[0], WAfter[0], 0.0f);
	if (TestEqual(TEXT("Zero-weight sample still reports its TD-error"), ZeroTD.Num(), 1))
	{
		TestTrue(TEXT("Zero-weight TD-error is non-zero"), FMath::Abs(ZeroTD[0]) > 100.0f);
	}

	// Mismatched arrays return empty and emit the expected validation error.
	const TArray<float> Invalid = Network->TrainOnQBatch(States, { 0 }, Targets, NoWeights, 0.1f);
	TestEqual(TEXT("Mismatched batch arrays are rejected"), Invalid.Num(), 0);

	return true;
}

// End-to-end sanity: the agent learns a trivial two-action bandit.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLBanditConvergenceTest,
	"DeepRL.Agent.BanditConvergence",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLBanditConvergenceTest::RunTest(const FString& Parameters)
{
	UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
	const TArray<int32> LayerSizes = { 1, 8, 2 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear };
	Agent->InitializeAgent(LayerSizes, Activations, ENNOptimizer::Adam,
		/*LearningRate*/ 0.01f, /*Gamma*/ 0.99f,
		/*EpsilonStart*/ 1.0f, /*EpsilonEnd*/ 0.1f, /*EpsilonDecay*/ 0.99f,
		/*BatchSize*/ 16, /*ReplayBufferSize*/ 256, /*TargetUpdateFrequency*/ 10, /*MinExperienceToTrain*/ 16,
		ENNWeightInit::He, ENNLossType::Huber_loss, /*GradientClipping*/ 1.0f, /*Tau*/ 0.005f,
		/*UseRewardClipping*/ false, /*RewardClipMin*/ -1.0f, /*RewardClipMax*/ 1.0f);

	const TArray<float> State = { 1.0f };
	for (int32 i = 0; i < 40; ++i)
	{
		const int32 Action = i % 2;
		const float Reward = (Action == 0) ? 1.0f : 0.0f;
		Agent->StoreTransition(State, Action, Reward, State, true); // One-step bandit episode.
	}

	for (int32 i = 0; i < 500; ++i)
	{
		if (!Agent->TrainAgent())
		{
			AddError(TEXT("TrainAgent unexpectedly returned false during bandit training."));
			return false;
		}
	}

	Agent->SetEpsilon(0.0f);
	TArray<float> QValues;
	const int32 GreedyAction = Agent->SelectAction(State, QValues);
	if (!TestEqual(TEXT("Agent exposes two Q-values"), QValues.Num(), 2))
	{
		return false;
	}
	TestEqual(TEXT("Greedy policy picks the rewarding action"), GreedyAction, 0);
	TestTrue(TEXT("Q(a0) clearly above Q(a1)"), QValues[0] > QValues[1] + 0.2f);
	TestEqual(TEXT("Q(a0) close to its true value (1.0)"), QValues[0], 1.0f, 0.25f);
	TestEqual(TEXT("Q(a1) close to its true value (0.0)"), QValues[1], 0.0f, 0.25f);

	return true;
}

// Validate when n-step windows become known, flushing at a boundary, and discounted reward aggregation.
// The windows are computed by the experience store when a batch is sampled, not when a step is stored.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLNStepAggregationTest,
	"DeepRL.Agent.NStepAggregation",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLNStepAggregationTest::RunTest(const FString& Parameters)
{
	const TArray<int32> LayerSizes = { 1, 4, 2 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::ReLU, ENNActivationFunction::Linear };

	auto MakeAgent = [&]() -> UDeepQLearningAgent*
	{
		UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
		Agent->InitializeAgent(LayerSizes, Activations, ENNOptimizer::Adam,
			0.001f, /*Gamma*/ 0.5f, 1.0f, 0.1f, 0.99f,
			/*BatchSize*/ 4, /*ReplayBufferSize*/ 64, 10, /*MinExperienceToTrain*/ 999,
			ENNWeightInit::He, ENNLossType::Huber_loss, 1.0f, 0.005f, false, -1.0f, 1.0f);
		Agent->NStepReturns = 3;
		return Agent;
	};

	// One row per logical step, drawn from many uniform samples (the draw is random, the rows are not).
	struct FRow
	{
		float Reward = 0.0f;
		int32 Steps = 0;
		bool bTerminal = false;
		float NextState = 0.0f;
		bool bSeen = false;
	};
	auto CollectRows = [this](UDeepQLearningAgent* Agent, int32 Steps, TArray<FRow>& OutRows) -> bool
	{
		FRLExperienceStore& Store = Agent->GetReplayBufferPtr()->GetStore();
		OutRows.Reset();
		OutRows.SetNum(Steps);
		FRLExperienceBatch Batch;
		FString Error;
		if (!TestTrue(TEXT("The experience store can be sampled"), Store.SampleUniform(256, 3, 0.5f, Batch, Error)))
		{
			return false;
		}
		for (int32 Row = 0; Row < Batch.BatchSize; ++Row)
		{
			const int32 Logical = Store.SlotToLogical(Batch.RowIds[Row]);
			if (!OutRows.IsValidIndex(Logical))
			{
				return false;
			}
			OutRows[Logical] = { Batch.Rewards[Row], Batch.StepsUsed[Row], Batch.Terminated[Row] != 0, Batch.NextObservations[Row], true };
		}
		return true;
	};

	// Four-step terminal episode with gamma 0.5.
	UDeepQLearningAgent* Agent = MakeAgent();
	const TArray<float> S0 = { 0.0f };
	const TArray<float> S1 = { 1.0f };
	const TArray<float> S2 = { 2.0f };
	const TArray<float> S3 = { 3.0f };
	const TArray<float> S4 = { 4.0f };
	FRLExperienceStore& Store = Agent->GetReplayBufferPtr()->GetStore();

	Agent->StoreTransition(S0, 0, 1.0f, S1, false);
	Agent->StoreTransition(S1, 1, 2.0f, S2, false);
	Agent->StoreTransition(S2, 0, 4.0f, S3, false);
	TestEqual(TEXT("Three raw steps are stored"), Agent->GetReplayBufferSize(), 3);
	TestEqual(TEXT("No 3-step window is known while the episode runs on"), Store.CountSampleableSteps(3), 0);
	Agent->StoreTransition(S3, 1, 16.0f, S4, true);
	TestEqual(TEXT("The terminal step is stored as a raw step too"), Agent->GetReplayBufferSize(), 4);
	TestEqual(TEXT("Its termination makes every window known"), Store.CountSampleableSteps(3), 4);

	// t0: 1 + 2*0.5 + 4*0.25 = 3 (n=3, non-terminal, bootstrap from S3).
	// t1: 2 + 4*0.5 + 16*0.25 = 8   (n=3, terminal)
	// t2: 4 + 16*0.5 = 12           (n=2, terminal)
	// t3: 16                        (n=1, terminal)
	TArray<FRow> Rows;
	if (!CollectRows(Agent, 4, Rows))
	{
		return false;
	}
	for (const FRow& Row : Rows)
	{
		if (!TestTrue(TEXT("Every step is drawn"), Row.bSeen))
		{
			return false;
		}
	}
	TestEqual(TEXT("t0 aggregated reward"), Rows[0].Reward, 3.0f, 1.e-4f);
	TestEqual(TEXT("t0 spans 3 steps"), Rows[0].Steps, 3);
	TestFalse(TEXT("t0 is not terminal"), Rows[0].bTerminal);
	TestEqual(TEXT("t0 bootstraps from S3 (3 steps ahead)"), Rows[0].NextState, S3[0], 1.e-6f);
	TestEqual(TEXT("t1 aggregated reward"), Rows[1].Reward, 8.0f, 1.e-4f);
	TestEqual(TEXT("t1 spans 3 steps"), Rows[1].Steps, 3);
	TestTrue(TEXT("t1 is terminal"), Rows[1].bTerminal);
	TestEqual(TEXT("t2 aggregated reward"), Rows[2].Reward, 12.0f, 1.e-4f);
	TestEqual(TEXT("t2 spans 2 steps"), Rows[2].Steps, 2);
	TestTrue(TEXT("t2 is terminal"), Rows[2].bTerminal);
	TestEqual(TEXT("t3 aggregated reward"), Rows[3].Reward, 16.0f, 1.e-4f);
	TestEqual(TEXT("t3 spans 1 step"), Rows[3].Steps, 1);
	TestTrue(TEXT("t3 is terminal"), Rows[3].bTerminal);

	// NotifyEpisodeEnd ends a truncated non-terminal episode while preserving bootstrap validity.
	UDeepQLearningAgent* TruncatedAgent = MakeAgent();
	TruncatedAgent->StoreTransition(S0, 0, 1.0f, S1, false);
	TruncatedAgent->StoreTransition(S1, 1, 4.0f, S2, false);
	FRLExperienceStore& TruncatedStore = TruncatedAgent->GetReplayBufferPtr()->GetStore();
	TestEqual(TEXT("Truncated episode: two raw steps, nothing sampleable yet"), TruncatedAgent->GetReplayBufferSize(), 2);
	TestEqual(TEXT("Nothing is known while the episode is open"), TruncatedStore.CountSampleableSteps(3), 0);
	TruncatedAgent->NotifyEpisodeEnd();
	TestEqual(TEXT("NotifyEpisodeEnd keeps the two steps"), TruncatedAgent->GetReplayBufferSize(), 2);
	TestEqual(TEXT("NotifyEpisodeEnd makes the shortened windows known"), TruncatedStore.CountSampleableSteps(3), 2);
	TruncatedAgent->NotifyEpisodeEnd();
	TestEqual(TEXT("NotifyEpisodeEnd is idempotent"), TruncatedStore.CountSampleableSteps(3), 2);
	TestEqual(TEXT("And does not add steps"), TruncatedAgent->GetReplayBufferSize(), 2);

	TArray<FRow> TruncatedRows;
	if (CollectRows(TruncatedAgent, 2, TruncatedRows))
	{
		TestEqual(TEXT("Truncated t0 reward"), TruncatedRows[0].Reward, 3.0f, 1.e-4f);
		TestEqual(TEXT("Truncated t0 spans 2 steps"), TruncatedRows[0].Steps, 2);
		TestFalse(TEXT("Truncated t0 keeps bootstrapping (not terminal)"), TruncatedRows[0].bTerminal);
		TestEqual(TEXT("Truncated t0 bootstraps from the final observation"), TruncatedRows[0].NextState, S2[0], 1.e-6f);
		TestEqual(TEXT("Truncated t1 reward"), TruncatedRows[1].Reward, 4.0f, 1.e-4f);
		TestEqual(TEXT("Truncated t1 spans 1 step"), TruncatedRows[1].Steps, 1);
		TestFalse(TEXT("Truncated t1 keeps bootstrapping (not terminal)"), TruncatedRows[1].bTerminal);
	}

	return true;
}

// PER follows priorities, normalizes IS weights, and survives a save and load of the replay container.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLPrioritizedReplayTest,
	"DeepRL.ReplayBuffer.PrioritizedSamplingAndSerialization",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLPrioritizedReplayTest::RunTest(const FString& Parameters)
{
	const TArray<float> S0 = { 0.0f };
	const TArray<float> S1 = { 1.0f };

	UReplayBuffer* Buffer = NewObject<UReplayBuffer>(GetTransientPackage());
	Buffer->InitializeBuffer(8);
	for (int32 i = 0; i < 4; ++i)
	{
		Buffer->AddTransition(S0, /*Action=slot id*/ i, 0.0f, S1, /*bIsDone*/ true);
	}
	FRLExperienceStore& Store = Buffer->GetStore();
	Store.SetPriorityAlpha(0.6f);

	FRLExperienceBatch Batch;
	FString Error;
	TestTrue(TEXT("Prioritized sampling works with uniform priorities"),
		Store.SamplePrioritized(4, 1, 0.99f, 0.4f, Batch, Error));

	// Boost slot one so it dominates sampling.
	Store.UpdatePriorities({ 0, 1, 2, 3 }, { 0.0f, 10.0f, 0.0f, 0.0f });

	int32 HighPriorityDraws = 0;
	int32 TotalDraws = 0;
	bool bWeightsValid = true;
	bool bHighPriorityWeightIsSmaller = true;
	for (int32 Iteration = 0; Iteration < 32; ++Iteration)
	{
		if (!Store.SamplePrioritized(4, 1, 0.99f, 0.4f, Batch, Error))
		{
			AddError(TEXT("Prioritized sampling failed after priority update."));
			return false;
		}
		for (int32 k = 0; k < Batch.RowIds.Num(); ++k)
		{
			TotalDraws++;
			if (Batch.RowIds[k] == 1)
			{
				HighPriorityDraws++;
				// The oversampled entry must receive a smaller IS weight.
				if (Batch.Weights[k] > 0.6f && Batch.RowIds.Contains(0))
				{
					bHighPriorityWeightIsSmaller = false;
				}
			}
			if (Batch.Weights[k] <= 0.0f || Batch.Weights[k] > 1.0f + UE_KINDA_SMALL_NUMBER)
			{
				bWeightsValid = false;
			}
		}
	}
	TestTrue(TEXT("High-priority sample dominates the draws (>60%)"), HighPriorityDraws > (TotalDraws * 6) / 10);
	TestTrue(TEXT("IS weights stay in (0, 1]"), bWeightsValid);
	TestTrue(TEXT("Over-sampled transitions get smaller IS weights"), bHighPriorityWeightIsSmaller);

	// A new step receives the maximum priority, and the container preserves priorities and steps.
	Buffer->AddTransition(S0, 4, 0.5f, S1, true);

	FBufferArchive SaveArchive;
	TestTrue(TEXT("SaveToArchive succeeds"), Buffer->SaveToArchive(SaveArchive));

	UReplayBuffer* Restored = NewObject<UReplayBuffer>(GetTransientPackage());
	FMemoryReader Reader(SaveArchive, true);
	TestTrue(TEXT("LoadFromArchive succeeds on a container"), Restored->LoadFromArchive(Reader));
	TestEqual(TEXT("All transitions restored"), Restored->GetCurrentSize(), 5);
	TestEqual(TEXT("The capacity of the container is adopted by a fresh buffer"), Restored->GetMaxSize(), 8);
	TArray<uint8> OriginalBytes, RestoredBytes;
	Buffer->GetStore().SerializeToBytes(OriginalBytes, Error);
	Restored->GetStore().SerializeToBytes(RestoredBytes, Error);
	TestTrue(TEXT("The restored store is identical to the saved one"), OriginalBytes == RestoredBytes);
	TArray<float> RestoredAction;
	TestTrue(TEXT("The last step keeps its action"), Restored->GetStore().CopyAction(4, RestoredAction) && RestoredAction[0] == 4.0f);

	// Restored boosted and maximum-priority slots must still dominate sampling.
	int32 RestoredHighDraws = 0;
	int32 RestoredTotal = 0;
	for (int32 Iteration = 0; Iteration < 32; ++Iteration)
	{
		if (!Restored->GetStore().SamplePrioritized(4, 1, 0.99f, 0.4f, Batch, Error))
		{
			AddError(TEXT("Prioritized sampling failed on the restored buffer."));
			return false;
		}
		for (const int32 Slot : Batch.RowIds)
		{
			RestoredTotal++;
			if (Slot == 1 || Slot == 4)
			{
				RestoredHighDraws++;
			}
		}
	}
	TestTrue(TEXT("Priorities survive serialization (skewed sampling after reload)"),
		RestoredHighDraws > (RestoredTotal * 6) / 10);

	// A handcrafted legacy archive (the old per-transition payload) is refused and changes nothing.
	FBufferArchive LegacyArchive;
	{
		int32 MaxSize = 4, CurrentIndex = 2, TransitionCount = 2;
		uint8 IsFull = 0;
		LegacyArchive << MaxSize;
		LegacyArchive << CurrentIndex;
		LegacyArchive << IsFull;
		LegacyArchive << TransitionCount;
		for (int32 i = 0; i < TransitionCount; ++i)
		{
			int32 StateCount = 1; float StateValue = 0.5f;
			LegacyArchive << StateCount; LegacyArchive << StateValue;
			int32 Action = i; float Reward = 1.0f;
			LegacyArchive << Action; LegacyArchive << Reward;
			int32 NextCount = 1; float NextValue = 1.5f;
			LegacyArchive << NextCount; LegacyArchive << NextValue;
			uint8 Done = 0;
			LegacyArchive << Done;
		}
	}
	AddExpectedError(TEXT("LoadFromArchive: The replay container is invalid"), EAutomationExpectedErrorFlags::Contains, 1);
	UReplayBuffer* LegacyBuffer = NewObject<UReplayBuffer>(GetTransientPackage());
	FMemoryReader LegacyReader(LegacyArchive, true);
	TestFalse(TEXT("A legacy archive is refused"), LegacyBuffer->LoadFromArchive(LegacyReader));
	TestEqual(TEXT("The buffer stays empty"), LegacyBuffer->GetCurrentSize(), 0);

	return true;
}

// Smoke-test Double DQN, n-step, and PER together, including beta annealing.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLAllFeaturesSmokeTest,
	"DeepRL.Agent.AllRainbowFeaturesSmoke",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLAllFeaturesSmokeTest::RunTest(const FString& Parameters)
{
	UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
	const TArray<int32> LayerSizes = { 1, 8, 2 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear };

	// Runtime options are mutable, while structural Dueling is set before InitializeAgent.
	Agent->bUseDoubleDQN = true;
	Agent->NStepReturns = 3;
	Agent->bUsePrioritizedReplay = true;
	Agent->bUseDuelingArchitecture = true;

	Agent->InitializeAgent(LayerSizes, Activations, ENNOptimizer::Adam,
		0.01f, 0.9f, 1.0f, 0.1f, 0.99f,
		/*BatchSize*/ 8, /*ReplayBufferSize*/ 128, 10, /*MinExperienceToTrain*/ 8,
		ENNWeightInit::He, ENNLossType::Huber_loss, 1.0f, 0.005f, false, -1.0f, 1.0f);

	// Six terminal ten-step episodes.
	for (int32 Episode = 0; Episode < 6; ++Episode)
	{
		for (int32 Step = 0; Step < 10; ++Step)
		{
			const TArray<float> State = { static_cast<float>(Step) / 10.0f };
			const TArray<float> NextState = { static_cast<float>(Step + 1) / 10.0f };
			Agent->StoreTransition(State, Step % 2, 0.1f, NextState, Step == 9);
		}
	}
	TestTrue(TEXT("n-step aggregation filled the buffer"), Agent->GetReplayBufferSize() >= 8);

	const float BetaBefore = Agent->CurrentPriorityBeta;
	for (int32 i = 0; i < 20; ++i)
	{
		if (!TestTrue(TEXT("TrainAgent succeeds with all features enabled"), Agent->TrainAgent()))
		{
			return false;
		}
	}
	TestTrue(TEXT("Beta anneals toward 1 during prioritized training"), Agent->CurrentPriorityBeta > BetaBefore);

	// The agent remains usable for action selection.
	TArray<float> QValues;
	const int32 Action = Agent->SelectAction({ 0.5f }, QValues);
	TestTrue(TEXT("SelectAction returns a valid action"), Action >= 0 && Action < 2);
	TestEqual(TEXT("Q-values exposed for both actions"), QValues.Num(), 2);

	return true;
}

// The Dueling head is transparent and its combination Jacobian is exact.
// This yields delta V = 0.2, delta A0 = +0.1, delta A1 = -0.1, and mean(dA) = 0.
// Expected update: delta Q0 = +0.3 and delta Q1 = +0.1.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLDuelingHeadMathTest,
	"DeepRL.NeuralNetwork.DuelingHeadMathAndTransparency",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLDuelingHeadMathTest::RunTest(const FString& Parameters)
{
	const TArray<int32> LayerSizes = { 1, 2 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::Linear };
	UNeuralNetwork* Network = NewObject<UNeuralNetwork>(GetTransientPackage());
	Network->CreateNeuralNetworkEx(LayerSizes.Num(), LayerSizes, Activations,
		ENNOptimizer::SGD, ENNWeightInit::Uniform, ENNLossType::Huber_loss, 1.0f, /*bDueling*/ true);

	TestTrue(TEXT("Network reports its dueling head"), Network->IsDuelingHead());
	TestEqual(TEXT("Output size stays the action count (head is transparent)"), Network->GetOutputLayerSize(), 2);

	const TArray<float> Input = { 1.0f };
	const TArray<float> Before = Network->Predict(Input);
	if (!TestEqual(TEXT("Predict returns one Q-value per action"), Before.Num(), 2))
	{
		return false;
	}

	const TArray<float> NoWeights;
	const TArray<float> TDErrors = Network->TrainOnQBatch({ { 1.0f } }, { 0 }, { 1000.0f }, NoWeights, 0.1f);
	if (!TestEqual(TEXT("One TD-error returned"), TDErrors.Num(), 1))
	{
		return false;
	}
	TestEqual(TEXT("TD-error is computed in Q-space"), TDErrors[0], 1000.0f - Before[0], 1.e-3f);

	const TArray<float> After = Network->Predict(Input);
	if (!TestEqual(TEXT("Predict still returns two Q-values"), After.Num(), 2))
	{
		return false;
	}
	TestEqual(TEXT("Trained action moves by V + advantage share (+0.3)"), After[0] - Before[0], 0.3f, 1.e-3f);
	TestEqual(TEXT("Other action moves by the shared V only (+0.1)"), After[1] - Before[1], 0.1f, 1.e-3f);

	// Supervised Backpropagate also traverses the head; targets equal predictions.
	// Current predictions as targets produce zero error and no change.
	UNeuralNetwork* SupervisedNet = NewObject<UNeuralNetwork>(GetTransientPackage());
	SupervisedNet->CreateNeuralNetworkEx(LayerSizes.Num(), LayerSizes, Activations,
		ENNOptimizer::SGD, ENNWeightInit::Uniform, ENNLossType::No_clipping, 1.0f, true);
	const TArray<float> SupBefore = SupervisedNet->Predict(Input);
	SupervisedNet->Backpropagate(Input, SupBefore, 0.1f);
	const TArray<float> SupAfter = SupervisedNet->Predict(Input);
	TestEqual(TEXT("Zero supervised error leaves dueling net unchanged (0)"), SupAfter[0], SupBefore[0], 1.e-6f);
	TestEqual(TEXT("Zero supervised error leaves dueling net unchanged (1)"), SupAfter[1], SupBefore[1], 1.e-6f);

	return true;
}

// v3 Dueling serialization persists the flag and remains trainable after load.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLDuelingRoundtripTest,
	"DeepRL.NeuralNetwork.DuelingSaveLoadRoundtrip",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLDuelingRoundtripTest::RunTest(const FString& Parameters)
{
	const TArray<int32> LayerSizes = { 2, 4, 3 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::ReLU, ENNActivationFunction::Linear };
	UNeuralNetwork* Source = NewObject<UNeuralNetwork>(GetTransientPackage());
	Source->CreateNeuralNetworkEx(LayerSizes.Num(), LayerSizes, Activations,
		ENNOptimizer::Adam, ENNWeightInit::He, ENNLossType::Huber_loss, 1.0f, /*bDueling*/ true);

	const TArray<float> Input = { 0.3f, -0.7f };
	const TArray<float> NoWeights;
	Source->TrainOnQBatch({ Input }, { 1 }, { 0.5f }, NoWeights, 0.01f);
	const TArray<float> ExpectedPrediction = Source->Predict(Input);
	if (!TestEqual(TEXT("Dueling source predicts 3 Q-values"), ExpectedPrediction.Num(), 3))
	{
		return false;
	}

	const FString RelativePath = TEXT("Tests/DeepRL_DuelingRoundtrip.model");
	if (!TestTrue(TEXT("SaveModel succeeds"), Source->SaveModel(RelativePath)))
	{
		return false;
	}

	UNeuralNetwork* Loaded = NewObject<UNeuralNetwork>(GetTransientPackage());
	const bool bLoaded = Loaded->LoadModel(RelativePath);

	const FString FullPath = FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() + TEXT("Models/") + RelativePath);
	IFileManager::Get().Delete(*FullPath, false, true, true);

	if (!TestTrue(TEXT("LoadModel succeeds on v6 data"), bLoaded))
	{
		return false;
	}
	TestTrue(TEXT("Dueling flag survives serialization"), Loaded->IsDuelingHead());
	TestEqual(TEXT("Output size preserved"), Loaded->GetOutputLayerSize(), 3);

	const TArray<float> LoadedPrediction = Loaded->Predict(Input);
	if (!TestEqual(TEXT("Loaded dueling net predicts 3 Q-values"), LoadedPrediction.Num(), 3))
	{
		return false;
	}
	for (int32 a = 0; a < 3; ++a)
	{
		TestEqual(FString::Printf(TEXT("Prediction identical after roundtrip (%d)"), a), LoadedPrediction[a], ExpectedPrediction[a]);
	}

	const TArray<float> PostTrainTD = Loaded->TrainOnQBatch({ Input }, { 0 }, { 1.0f }, NoWeights, 0.01f);
	TestEqual(TEXT("Loaded dueling network still trains"), PostTrainTD.Num(), 1);

	return true;
}

// End-to-end Dueling agent learns the trivial bandit.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLDuelingBanditTest,
	"DeepRL.Agent.DuelingBanditConvergence",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLDuelingBanditTest::RunTest(const FString& Parameters)
{
	UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
	Agent->bUseDuelingArchitecture = true; // Structural option set before InitializeAgent.

	const TArray<int32> LayerSizes = { 1, 8, 2 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear };
	Agent->InitializeAgent(LayerSizes, Activations, ENNOptimizer::Adam,
		/*LearningRate*/ 0.01f, /*Gamma*/ 0.99f,
		/*EpsilonStart*/ 1.0f, /*EpsilonEnd*/ 0.1f, /*EpsilonDecay*/ 0.99f,
		/*BatchSize*/ 16, /*ReplayBufferSize*/ 256, /*TargetUpdateFrequency*/ 10, /*MinExperienceToTrain*/ 16,
		ENNWeightInit::He, ENNLossType::Huber_loss, /*GradientClipping*/ 1.0f, /*Tau*/ 0.005f,
		/*UseRewardClipping*/ false, /*RewardClipMin*/ -1.0f, /*RewardClipMax*/ 1.0f);

	const TArray<float> State = { 1.0f };
	for (int32 i = 0; i < 40; ++i)
	{
		const int32 Action = i % 2;
		Agent->StoreTransition(State, Action, (Action == 0) ? 1.0f : 0.0f, State, true);
	}
	for (int32 i = 0; i < 500; ++i)
	{
		if (!Agent->TrainAgent())
		{
			AddError(TEXT("TrainAgent unexpectedly returned false during dueling bandit training."));
			return false;
		}
	}

	Agent->SetEpsilon(0.0f);
	TArray<float> QValues;
	const int32 GreedyAction = Agent->SelectAction(State, QValues);
	if (!TestEqual(TEXT("Two Q-values exposed (head is transparent)"), QValues.Num(), 2))
	{
		return false;
	}
	TestEqual(TEXT("Dueling agent picks the rewarding action"), GreedyAction, 0);
	TestTrue(TEXT("Q(a0) clearly above Q(a1)"), QValues[0] > QValues[1] + 0.2f);
	TestEqual(TEXT("Q(a0) close to 1.0"), QValues[0], 1.0f, 0.25f);
	TestEqual(TEXT("Q(a1) close to 0.0"), QValues[1], 0.0f, 0.25f);

	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLNoisyInitializationTest,
	"DeepRL.NeuralNetwork.NoisyInitialization",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLNoisyInitializationTest::RunTest(const FString& Parameters)
{
	const TArray<int32> LayerSizes = { 4, 2 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::Linear };
	const float Sigma0 = 0.6f;
	const float ExpectedSigma = Sigma0 / FMath::Sqrt(4.0f);
	const float MuBound = 1.0f / FMath::Sqrt(4.0f);
	UNeuralNetwork* Network = DeepRLTestHelpers::MakeNoisyNetwork(
		LayerSizes, Activations, ENNOptimizer::SGD, false, Sigma0);

	TestTrue(TEXT("Network reports noisy mode"), Network->IsNoisy());
	for (int32 ToNode = 0; ToNode < 2; ++ToNode)
	{
		for (int32 FromNode = 0; FromNode < 4; ++FromNode)
		{
			TestEqual(TEXT("Weight sigma follows sigma0/sqrt(fan-in)"),
				Network->GetNoisySigmaWeight(0, ToNode, FromNode), ExpectedSigma, 1.e-6f);
			const float Mu = Network->GetMeanWeight(0, ToNode, FromNode);
			TestTrue(TEXT("Weight mu is inside the factorized-Noisy uniform range"), Mu >= -MuBound && Mu <= MuBound);
		}
		TestEqual(TEXT("Bias sigma follows sigma0/sqrt(fan-in)"),
			Network->GetNoisySigmaBias(0, ToNode), ExpectedSigma, 1.e-6f);
		const float BiasMu = Network->GetMeanBias(0, ToNode);
		TestTrue(TEXT("Bias mu is inside the factorized-Noisy uniform range"), BiasMu >= -MuBound && BiasMu <= MuBound);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLNoisyFixedNoiseTest,
	"DeepRL.NeuralNetwork.NoisyFixedNoiseDeterminism",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLNoisyFixedNoiseTest::RunTest(const FString& Parameters)
{
	UNeuralNetwork* Network = DeepRLTestHelpers::MakeNoisyNetwork(
		{ 3, 4, 2 }, { ENNActivationFunction::ReLU, ENNActivationFunction::Linear });
	const TArray<float> Input = { 0.7f, -0.2f, 1.1f };
	const TArray<float> First = Network->Predict(Input);
	const TArray<float> Second = Network->Predict(Input);
	if (!TestEqual(TEXT("Noisy network predicts both outputs"), First.Num(), 2)
		|| !TestEqual(TEXT("Second prediction has the same size"), Second.Num(), 2))
	{
		return false;
	}
	TestEqual(TEXT("Fixed noise is deterministic (output 0)"), Second[0], First[0], 0.0f);
	TestEqual(TEXT("Fixed noise is deterministic (output 1)"), Second[1], First[1], 0.0f);

	bool bChanged = false;
	for (int32 Attempt = 0; Attempt < 8 && !bChanged; ++Attempt)
	{
		Network->ResampleNoise();
		const TArray<float> Resampled = Network->Predict(Input);
		bChanged = Resampled.Num() == First.Num()
			&& (FMath::Abs(Resampled[0] - First[0]) > 1.e-6f || FMath::Abs(Resampled[1] - First[1]) > 1.e-6f);
	}
	TestTrue(TEXT("Resampling changes the prediction while sigma is non-zero"), bChanged);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLNoisyZeroSigmaTest,
	"DeepRL.NeuralNetwork.NoisyZeroSigmaMatchesMeanNetwork",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLNoisyZeroSigmaTest::RunTest(const FString& Parameters)
{
	const TArray<int32> LayerSizes = { 2, 2 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::Linear };
	UNeuralNetwork* Noisy = DeepRLTestHelpers::MakeNoisyNetwork(LayerSizes, Activations, ENNOptimizer::SGD);
	UNeuralNetwork* MeanOnly = DeepRLTestHelpers::MakeNetwork(LayerSizes, Activations,
		ENNOptimizer::SGD, ENNWeightInit::Uniform, ENNLossType::Huber_loss, 1.0f);

	for (int32 ToNode = 0; ToNode < 2; ++ToNode)
	{
		for (int32 FromNode = 0; FromNode < 2; ++FromNode)
		{
			TestTrue(TEXT("Weight sigma can be forced to zero"), Noisy->SetNoisySigmaWeight(0, ToNode, FromNode, 0.0f));
			TestTrue(TEXT("Mean weight copied to the non-noisy network"),
				MeanOnly->SetMeanWeight(0, ToNode, FromNode, Noisy->GetMeanWeight(0, ToNode, FromNode)));
		}
		TestTrue(TEXT("Bias sigma can be forced to zero"), Noisy->SetNoisySigmaBias(0, ToNode, 0.0f));
		TestTrue(TEXT("Mean bias copied to the non-noisy network"),
			MeanOnly->SetMeanBias(0, ToNode, Noisy->GetMeanBias(0, ToNode)));
	}

	const TArray<float> Input = { 0.25f, -0.75f };
	Noisy->ResampleNoise();
	const TArray<float> NoisyPrediction = Noisy->Predict(Input);
	const TArray<float> MeanPrediction = MeanOnly->Predict(Input);
	if (!TestEqual(TEXT("Both networks return two outputs"), NoisyPrediction.Num(), MeanPrediction.Num()))
	{
		return false;
	}
	for (int32 Output = 0; Output < MeanPrediction.Num(); ++Output)
	{
		TestEqual(TEXT("Zero sigma removes the noise exactly"), NoisyPrediction[Output], MeanPrediction[Output], 1.e-6f);
	}
	return true;
}

// Disabling the noise must reproduce the mean-weight network exactly, and must survive the
// ResampleNoise calls that the training and inference paths issue unconditionally.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLNoiseDisabledMatchesMeanTest,
	"DeepRL.NeuralNetwork.NoiseDisabledMatchesMeanWeights",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLNoiseDisabledMatchesMeanTest::RunTest(const FString& Parameters)
{
	const TArray<int32> LayerSizes = { 2, 3, 2 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::ReLU, ENNActivationFunction::Linear };
	UNeuralNetwork* Noisy = DeepRLTestHelpers::MakeNoisyNetwork(LayerSizes, Activations, ENNOptimizer::SGD);
	UNeuralNetwork* MeanOnly = DeepRLTestHelpers::MakeNetwork(LayerSizes, Activations,
		ENNOptimizer::SGD, ENNWeightInit::Uniform, ENNLossType::Huber_loss, 1.0f);

	// Copy mu across without touching sigma, so any difference can only come from the noise term.
	for (int32 Layer = 0; Layer < LayerSizes.Num() - 1; ++Layer)
	{
		for (int32 ToNode = 0; ToNode < LayerSizes[Layer + 1]; ++ToNode)
		{
			for (int32 FromNode = 0; FromNode < LayerSizes[Layer]; ++FromNode)
			{
				TestTrue(TEXT("Mean weight copied to the non-noisy network"),
					MeanOnly->SetMeanWeight(Layer, ToNode, FromNode, Noisy->GetMeanWeight(Layer, ToNode, FromNode)));
			}
			TestTrue(TEXT("Mean bias copied to the non-noisy network"),
				MeanOnly->SetMeanBias(Layer, ToNode, Noisy->GetMeanBias(Layer, ToNode)));
		}
	}

	const TArray<float> Input = { 0.4f, -0.9f };
	TestTrue(TEXT("Noise is enabled by default"), Noisy->IsNoiseEnabled());

	Noisy->SetNoiseEnabled(false);
	TestFalse(TEXT("Noise reports disabled"), Noisy->IsNoiseEnabled());

	const TArray<float> Frozen = Noisy->Predict(Input);
	const TArray<float> Mean = MeanOnly->Predict(Input);
	if (!TestEqual(TEXT("Both networks return the same output count"), Frozen.Num(), Mean.Num()))
	{
		return false;
	}
	for (int32 Output = 0; Output < Mean.Num(); ++Output)
	{
		TestEqual(TEXT("Disabled noise evaluates at the mean weights"), Frozen[Output], Mean[Output], 1.e-6f);
	}

	// ResampleNoise stays a no-op while disabled; the sigma parameters are untouched and available.
	for (int32 Attempt = 0; Attempt < 4; ++Attempt)
	{
		Noisy->ResampleNoise();
		const TArray<float> Again = Noisy->Predict(Input);
		for (int32 Output = 0; Output < Mean.Num(); ++Output)
		{
			TestEqual(TEXT("Resampling while disabled cannot reintroduce noise"), Again[Output], Mean[Output], 1.e-6f);
		}
	}

	Noisy->SetNoiseEnabled(true);
	TestTrue(TEXT("Noise reports enabled again"), Noisy->IsNoiseEnabled());
	bool bChanged = false;
	for (int32 Attempt = 0; Attempt < 8 && !bChanged; ++Attempt)
	{
		Noisy->ResampleNoise();
		const TArray<float> Restored = Noisy->Predict(Input);
		bChanged = FMath::Abs(Restored[0] - Mean[0]) > 1.e-6f || FMath::Abs(Restored[1] - Mean[1]) > 1.e-6f;
	}
	TestTrue(TEXT("Re-enabling restores stochastic predictions"), bChanged);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLHardMapContinuationIsolationTest,
	"DeepRL.DQL.HardMapContinuationIsolation",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLHardMapContinuationIsolationTest::RunTest(const FString& Parameters)
{
	// Both agents enter the existing evaluation. Only one receives additional benchmark inference.
	// Following them through further learning detects RNG, optimizer, replay/PER and target drift.
	for (int32 Variant = 0; Variant < 3; ++Variant)
	{
		const auto Create = [Variant]()
		{
			UDeepQLearningAgent* A = NewObject<UDeepQLearningAgent>(GetTransientPackage());
			A->SetRandomSeed(90127);
			A->ConfigureRainbow(Variant == 2, Variant == 2, Variant >= 1, Variant == 2,
				Variant == 2 ? 3 : 1, Variant == 2, 0.6f, 0.4f, 0.001f, 0.5f, 51, -20, 20);
			A->InitializeAgent({2,8,4}, {ENNActivationFunction::ReLU, ENNActivationFunction::Linear},
				ENNOptimizer::Adam, 0.003f, 0.9f, 0.9f, 0.1f, 0.995f, 4, 128, 7, 4,
				ENNWeightInit::He, ENNLossType::Huber_loss, 1, 0, false, -20, 20);
			return A;
		};
		UDeepQLearningAgent* Control = Create();
		UDeepQLearningAgent* Benchmark = Create();
		for (int32 Step = 0; Step < 180; ++Step)
		{
			const TArray<float> State = {static_cast<float>(Step % 11) / 11, 0.25f};
			const TArray<float> Next = {static_cast<float>((Step + 1) % 11) / 11, 0.25f};
			TArray<float> CQ, BQ;
			const int32 CA = Control->SelectAction(State,CQ), BA = Benchmark->SelectAction(State,BQ);
			if (!TestEqual(TEXT("Continuation action is identical"), BA, CA)
				|| !TestTrue(TEXT("Continuation Q values/noise are bit-identical"), CQ == BQ)) return false;
			const bool Terminal = Step % 11 == 10;
			const float Reward = Terminal ? 1.0f : -0.01f;
			Control->StoreTransition(State,CA,Reward,Next,Terminal);
			Benchmark->StoreTransition(State,BA,Reward,Next,Terminal);
			TestEqual(TEXT("Training update eligibility unchanged"),Benchmark->TrainAgent(),Control->TrainAgent());
			Control->UpdateEpsilon(); Benchmark->UpdateEpsilon();
			if (Step == 39 || Step == 83 || Step == 127)
			{
				// This checkpoint interrupts an unfinished training episode: close the queue on both paths.
				Control->NotifyEpisodeEnd(); Benchmark->NotifyEpisodeEnd();
				const int32 ReplayBefore = Benchmark->GetReplayBufferSize();
				const float EpsilonBefore = Benchmark->GetEpsilon();
				Control->SetEvaluationMode(true); Benchmark->SetEvaluationMode(true);
				Control->SelectAction(State,CQ); Benchmark->SelectAction(State,BQ);
				for (int32 Episode = 0; Episode < 10; ++Episode)
					for (int32 Frame = 0; Frame < 17; ++Frame)
					{
						Benchmark->SelectAction({static_cast<float>(Frame)/17,static_cast<float>(Episode)/10}, BQ);
						TestFalse(TEXT("Frozen training is rejected"),Benchmark->TrainAgent());
					}
				TestEqual(TEXT("No benchmark replay insertion"),Benchmark->GetReplayBufferSize(),ReplayBefore);
				Benchmark->SetEvaluationMode(true); // Re-entry must not change the saved epsilon/noise state.
				Control->SetEvaluationMode(false); Benchmark->SetEvaluationMode(false);
				TestEqual(TEXT("Exploration rate restored exactly"),Benchmark->GetEpsilon(),EpsilonBefore);
			}
		}
		Control->NotifyEpisodeEnd(); Benchmark->NotifyEpisodeEnd();
		TestEqual(TEXT("Final replay count matches"),Benchmark->GetReplayBufferSize(),Control->GetReplayBufferSize());
		FRLExperienceBatch CB, BB;
		FString ControlError, BenchmarkError;
		TestTrue(TEXT("Control replay samples"),Control->GetReplayBufferPtr()->GetStore().SampleUniform(32,1,0.99f,CB,ControlError));
		TestTrue(TEXT("Benchmark replay samples"),Benchmark->GetReplayBufferPtr()->GetStore().SampleUniform(32,1,0.99f,BB,BenchmarkError));
		TestTrue(TEXT("Replay random sequence and states match"),CB.RowIds==BB.RowIds && CB.Observations==BB.Observations && CB.NextObservations==BB.NextObservations);
		TestTrue(TEXT("Replay actions match"),CB.Actions==BB.Actions);
		TestTrue(TEXT("N-step horizons match"),CB.StepsUsed==BB.StepsUsed);
		TestTrue(TEXT("N-step rewards match"),CB.Rewards==BB.Rewards);
	}
	return true;
}

// A NoisyNet ignores epsilon, so evaluation mode is the only way to make its policy deterministic.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLEvaluationModeFreezesNoisyPolicyTest,
	"DeepRL.DQL.EvaluationModeFreezesNoisyPolicy",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLEvaluationModeFreezesNoisyPolicyTest::RunTest(const FString& Parameters)
{
	UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
	Agent->ConfigureRainbow(
		/*bUseDoubleDQN*/ false,
		/*bUseDuelingArchitecture*/ false,
		/*bUseNoisyNetworks*/ true,
		/*bUseDistributionalRL*/ false,
		/*NStepReturns*/ 1,
		/*bUsePrioritizedReplay*/ false,
		/*PriorityAlpha*/ 0.6f,
		/*PriorityBetaStart*/ 0.4f,
		/*PriorityBetaIncrement*/ 0.0001f,
		/*NoisySigma0*/ 0.5f);

	const TArray<int32> LayerSizes = { 2, 8, 3 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::ReLU, ENNActivationFunction::Linear };
	Agent->InitializeAgent(LayerSizes, Activations, ENNOptimizer::Adam,
		0.01f, 0.9f, 1.0f, 0.1f, 0.99f,
		/*BatchSize*/ 8, /*ReplayBufferSize*/ 128, 10, /*MinExperienceToTrain*/ 8,
		ENNWeightInit::He, ENNLossType::Huber_loss, 1.0f, 0.005f, false, -1.0f, 1.0f);

	TestFalse(TEXT("A fresh agent is not in evaluation mode"), Agent->IsEvaluationMode());
	TestTrue(TEXT("A fresh agent is training"), Agent->IsTraining());

	// Fill the replay buffer so that TrainAgent would succeed if training were still enabled.
	for (int32 Step = 0; Step < 40; ++Step)
	{
		const TArray<float> State = { static_cast<float>(Step) / 40.0f, 0.5f };
		const TArray<float> NextState = { static_cast<float>(Step + 1) / 40.0f, 0.5f };
		Agent->StoreTransition(State, Step % 3, 0.1f, NextState, Step % 10 == 9);
	}
	TestTrue(TEXT("Training runs before evaluation mode"), Agent->TrainAgent());

	const TArray<float> Probe = { 0.3f, -0.6f };
	TArray<float> FirstQ;
	Agent->SelectAction(Probe, FirstQ);
	bool bStochastic = false;
	for (int32 Attempt = 0; Attempt < 8 && !bStochastic; ++Attempt)
	{
		TArray<float> AgainQ;
		Agent->SelectAction(Probe, AgainQ);
		bStochastic = AgainQ.Num() == FirstQ.Num() && !AgainQ.IsEmpty()
			&& FMath::Abs(AgainQ[0] - FirstQ[0]) > 1.e-6f;
	}
	TestTrue(TEXT("A training NoisyNet gives a stochastic policy"), bStochastic);

	Agent->SetEvaluationMode(true);
	TestTrue(TEXT("Evaluation mode is reported"), Agent->IsEvaluationMode());
	TestFalse(TEXT("Evaluation mode disables training"), Agent->IsTraining());
	TestEqual(TEXT("Evaluation mode forces epsilon to zero"), Agent->GetEpsilon(), 0.0f);
	TestFalse(TEXT("Evaluation mode refuses to train"), Agent->TrainAgent());

	TArray<float> FrozenQ;
	const int32 FrozenAction = Agent->SelectAction(Probe, FrozenQ);
	if (!TestEqual(TEXT("Frozen policy returns one Q-value per action"), FrozenQ.Num(), 3))
	{
		return false;
	}
	for (int32 Attempt = 0; Attempt < 8; ++Attempt)
	{
		TArray<float> RepeatQ;
		const int32 RepeatAction = Agent->SelectAction(Probe, RepeatQ);
		TestEqual(TEXT("Frozen policy repeats the same action"), RepeatAction, FrozenAction);
		for (int32 Output = 0; Output < FrozenQ.Num(); ++Output)
		{
			TestEqual(TEXT("Frozen policy repeats the same Q-values"), RepeatQ[Output], FrozenQ[Output], 0.0f);
		}
	}

	Agent->SetEvaluationMode(false);
	TestFalse(TEXT("Leaving evaluation mode is reported"), Agent->IsEvaluationMode());
	TestTrue(TEXT("Leaving evaluation mode restores training"), Agent->IsTraining());
	TestTrue(TEXT("Training runs again after evaluation"), Agent->TrainAgent());
	return true;
}

// Without NoisyNet, evaluation mode must silence epsilon-greedy and give the exploration rate back.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLEvaluationModeRestoresEpsilonTest,
	"DeepRL.DQL.EvaluationModeRestoresEpsilon",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLEvaluationModeRestoresEpsilonTest::RunTest(const FString& Parameters)
{
	UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
	const TArray<int32> LayerSizes = { 2, 8, 4 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::ReLU, ENNActivationFunction::Linear };
	Agent->InitializeAgent(LayerSizes, Activations, ENNOptimizer::Adam,
		0.01f, 0.9f, 1.0f, 0.1f, 0.99f,
		/*BatchSize*/ 8, /*ReplayBufferSize*/ 128, 10, /*MinExperienceToTrain*/ 8,
		ENNWeightInit::He, ENNLossType::Huber_loss, 1.0f, 0.005f, false, -1.0f, 1.0f);

	// Epsilon 1 makes every training action uniformly random, so a frozen policy is easy to detect.
	Agent->SetEpsilon(1.0f);
	TestEqual(TEXT("Epsilon was applied"), Agent->GetEpsilon(), 1.0f);

	Agent->SetEvaluationMode(true);
	TestEqual(TEXT("Evaluation mode zeroes epsilon"), Agent->GetEpsilon(), 0.0f);

	const TArray<float> Probe = { -0.2f, 0.8f };
	TArray<float> QValues;
	const int32 GreedyAction = Agent->SelectAction(Probe, QValues);
	for (int32 Attempt = 0; Attempt < 16; ++Attempt)
	{
		TArray<float> RepeatQ;
		TestEqual(TEXT("Zero epsilon removes random actions"), Agent->SelectAction(Probe, RepeatQ), GreedyAction);
	}

	// Decay is decoupled from training and the runner keeps calling it, so zero must be a fixed point.
	Agent->UpdateEpsilon();
	TestEqual(TEXT("Decaying at zero epsilon changes nothing"), Agent->GetEpsilon(), 0.0f);

	Agent->SetEvaluationMode(false);
	TestEqual(TEXT("Leaving evaluation restores the previous epsilon"), Agent->GetEpsilon(), 1.0f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLNoisyLearningAndRoundtripTest,
	"DeepRL.NeuralNetwork.NoisySigmaLearningAndV6Roundtrip",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLNoisyLearningAndRoundtripTest::RunTest(const FString& Parameters)
{
	const TArray<int32> LayerSizes = { 2, 3, 2 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear };
	UNeuralNetwork* Source = DeepRLTestHelpers::MakeNoisyNetwork(LayerSizes, Activations, ENNOptimizer::Adam);

	const float InitialSigma = Source->GetNoisySigmaWeight(0, 0, 0);
	const TArray<TArray<float>> States = { { 1.0f, -0.5f }, { -0.25f, 0.75f } };
	const TArray<int32> Actions = { 0, 1 };
	const TArray<float> Targets = { 1.0f, -1.0f };
	const TArray<float> NoWeights;
	for (int32 Step = 0; Step < 40; ++Step)
	{
		const TArray<float> TDErrors = Source->TrainOnQBatch(States, Actions, Targets, NoWeights, 0.01f);
		if (TDErrors.Num() != States.Num())
		{
			AddError(TEXT("Noisy batch training failed before the roundtrip."));
			return false;
		}
	}

	bool bSigmaMoved = false;
	for (int32 Layer = 0; Layer < LayerSizes.Num() - 1; ++Layer)
	{
		const float LayerInitialSigma = 0.5f / FMath::Sqrt(static_cast<float>(LayerSizes[Layer]));
		for (int32 ToNode = 0; ToNode < LayerSizes[Layer + 1]; ++ToNode)
		{
			for (int32 FromNode = 0; FromNode < LayerSizes[Layer]; ++FromNode)
			{
				bSigmaMoved |= !FMath::IsNearlyEqual(Source->GetNoisySigmaWeight(Layer, ToNode, FromNode), LayerInitialSigma, 1.e-6f);
			}
			bSigmaMoved |= !FMath::IsNearlyEqual(Source->GetNoisySigmaBias(Layer, ToNode), LayerInitialSigma, 1.e-6f);
		}
	}
	TestTrue(TEXT("At least one learned sigma changed"), bSigmaMoved);
	TestTrue(TEXT("The inspected sigma was initialized non-zero"), InitialSigma > 0.0f);

	const FString RelativePath = TEXT("Tests/DeepRL_NoisyRoundtrip.model");
	if (!TestTrue(TEXT("Noisy v6 SaveModel succeeds"), Source->SaveModel(RelativePath)))
	{
		return false;
	}
	UNeuralNetwork* Loaded = NewObject<UNeuralNetwork>(GetTransientPackage());
	const bool bLoaded = Loaded->LoadModel(RelativePath);
	const FString FullPath = FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() + TEXT("Models/") + RelativePath);
	IFileManager::Get().Delete(*FullPath, false, true, true);
	if (!TestTrue(TEXT("Noisy v6 LoadModel succeeds"), bLoaded))
	{
		return false;
	}
	TestTrue(TEXT("Noisy flag survives v6 serialization"), Loaded->IsNoisy());

	for (int32 Layer = 0; Layer < LayerSizes.Num() - 1; ++Layer)
	{
		for (int32 ToNode = 0; ToNode < LayerSizes[Layer + 1]; ++ToNode)
		{
			for (int32 FromNode = 0; FromNode < LayerSizes[Layer]; ++FromNode)
			{
				TestEqual(TEXT("Weight mu survives v6"), Loaded->GetMeanWeight(Layer, ToNode, FromNode),
					Source->GetMeanWeight(Layer, ToNode, FromNode), 0.0f);
				TestEqual(TEXT("Weight sigma survives v6"), Loaded->GetNoisySigmaWeight(Layer, ToNode, FromNode),
					Source->GetNoisySigmaWeight(Layer, ToNode, FromNode), 0.0f);
				Source->SetNoisySigmaWeight(Layer, ToNode, FromNode, 0.0f);
				Loaded->SetNoisySigmaWeight(Layer, ToNode, FromNode, 0.0f);
			}
			TestEqual(TEXT("Bias mu survives v6"), Loaded->GetMeanBias(Layer, ToNode), Source->GetMeanBias(Layer, ToNode), 0.0f);
			TestEqual(TEXT("Bias sigma survives v6"), Loaded->GetNoisySigmaBias(Layer, ToNode), Source->GetNoisySigmaBias(Layer, ToNode), 0.0f);
			Source->SetNoisySigmaBias(Layer, ToNode, 0.0f);
			Loaded->SetNoisySigmaBias(Layer, ToNode, 0.0f);
		}
	}

	const TArray<float> SourceAtFixedZeroNoise = Source->Predict(States[0]);
	const TArray<float> LoadedAtFixedZeroNoise = Loaded->Predict(States[0]);
	for (int32 Output = 0; Output < SourceAtFixedZeroNoise.Num(); ++Output)
	{
		TestEqual(TEXT("Prediction matches after roundtrip at fixed zero noise"),
			LoadedAtFixedZeroNoise[Output], SourceAtFixedZeroNoise[Output], 0.0f);
	}

	const TArray<float> PostLoadTD = Loaded->TrainOnQBatch({ States[0] }, { 0 }, { 100.0f }, NoWeights, 0.01f);
	TestEqual(TEXT("Reloaded noisy network remains trainable"), PostLoadTD.Num(), 1);
	bool bReloadedSigmaTrains = false;
	for (int32 Layer = 0; Layer < LayerSizes.Num() - 1; ++Layer)
	{
		for (int32 ToNode = 0; ToNode < LayerSizes[Layer + 1]; ++ToNode)
		{
			for (int32 FromNode = 0; FromNode < LayerSizes[Layer]; ++FromNode)
			{
				bReloadedSigmaTrains |= FMath::Abs(Loaded->GetNoisySigmaWeight(Layer, ToNode, FromNode)) > 1.e-7f;
			}
			bReloadedSigmaTrains |= FMath::Abs(Loaded->GetNoisySigmaBias(Layer, ToNode)) > 1.e-7f;
		}
	}
	TestTrue(TEXT("Reloaded sigma parameters continue training"), bReloadedSigmaTrains);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLNoisyBanditConvergenceTest,
	"DeepRL.Agent.NoisyBanditConvergence",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLNoisyBanditConvergenceTest::RunTest(const FString& Parameters)
{
	UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
	Agent->bUseNoisyNetworks = true;
	Agent->NoisySigma0 = 0.5f;
	Agent->InitializeAgent({ 1, 8, 2 }, { ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
		ENNOptimizer::Adam, 0.01f, 0.99f, 1.0f, 0.1f, 0.99f,
		16, 256, 10, 16, ENNWeightInit::He, ENNLossType::Huber_loss, 1.0f, 0.005f, false, -1.0f, 1.0f);
	TestEqual(TEXT("Noisy exploration forces epsilon to zero"), Agent->GetEpsilon(), 0.0f, 0.0f);
	Agent->SetEpsilon(1.0f);
	TestEqual(TEXT("SetEpsilon has no exploration effect in noisy mode"), Agent->GetEpsilon(), 0.0f, 0.0f);

	const TArray<float> State = { 1.0f };
	for (int32 i = 0; i < 64; ++i)
	{
		const int32 Action = i % 2;
		Agent->StoreTransition(State, Action, (Action == 0) ? 1.0f : -1.0f, State, true);
	}
	for (int32 Step = 0; Step < 800; ++Step)
	{
		if (!Agent->TrainAgent())
		{
			AddError(TEXT("TrainAgent unexpectedly failed during noisy bandit training."));
			return false;
		}
	}

	int32 RewardingActionCount = 0;
	float MeanGap = 0.0f;
	for (int32 Trial = 0; Trial < 32; ++Trial)
	{
		TArray<float> QValues;
		const int32 Action = Agent->SelectAction(State, QValues);
		RewardingActionCount += Action == 0 ? 1 : 0;
		if (QValues.Num() == 2)
		{
			MeanGap += QValues[0] - QValues[1];
		}
	}
	MeanGap /= 32.0f;
	TestTrue(TEXT("Noisy policy usually selects the rewarding action"), RewardingActionCount >= 28);
	TestTrue(TEXT("Rewarding action has a clear mean Q advantage"), MeanGap > 0.5f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLNoisyRainbowCompositionTest,
	"DeepRL.Agent.NoisyDuelingDoubleNStepPERComposition",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLNoisyRainbowCompositionTest::RunTest(const FString& Parameters)
{
	UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
	Agent->bUseDoubleDQN = true;
	Agent->NStepReturns = 3;
	Agent->bUsePrioritizedReplay = true;
	Agent->bUseDuelingArchitecture = true;
	Agent->bUseNoisyNetworks = true;
	Agent->InitializeAgent({ 2, 8, 3 }, { ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
		ENNOptimizer::Adam, 0.005f, 0.9f, 1.0f, 0.1f, 0.99f,
		8, 128, 10, 8, ENNWeightInit::He, ENNLossType::Huber_loss, 1.0f, 0.005f, false, -1.0f, 1.0f);

	for (int32 Episode = 0; Episode < 5; ++Episode)
	{
		for (int32 Step = 0; Step < 8; ++Step)
		{
			const TArray<float> State = { static_cast<float>(Step) / 8.0f, static_cast<float>(Episode) / 5.0f };
			const TArray<float> Next = { static_cast<float>(Step + 1) / 8.0f, static_cast<float>(Episode) / 5.0f };
			Agent->StoreTransition(State, Step % 3, Step % 3 == 0 ? 1.0f : 0.0f, Next, Step == 7);
		}
	}
	for (int32 Step = 0; Step < 20; ++Step)
	{
		if (!TestTrue(TEXT("All Rainbow components train together"), Agent->TrainAgent()))
		{
			return false;
		}
	}

	TArray<float> QValues;
	const int32 Action = Agent->SelectAction({ 0.5f, 0.5f }, QValues);
	TestTrue(TEXT("Composed noisy agent returns a valid action"), Action >= 0 && Action < 3);
	TestEqual(TEXT("Dueling head remains transparent with noisy layers"), QValues.Num(), 3);
	TestEqual(TEXT("Epsilon remains disabled in the composed mode"), Agent->GetEpsilon(), 0.0f, 0.0f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLLegacyV3ModelTest,
	"DeepRL.NeuralNetwork.LegacyV3ModelLoadsWithoutNoisy",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLLegacyV3ModelTest::RunTest(const FString& Parameters)
{
	const FString RelativePath = TEXT("Tests/DeepRL_LegacyV3.model");
	const FString FullPath = FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() + TEXT("Models/") + RelativePath);
	IFileManager::Get().MakeDirectory(*FPaths::GetPath(FullPath), true);

	FBufferArchive Archive;
	int32 Version = 3;
	int32 NumLayers = 2;
	TArray<int32> Sizes = { 1, 1 };
	TArray<ENNActivationFunction> Activations = { ENNActivationFunction::Linear };
	uint8 Optimizer = static_cast<uint8>(ENNOptimizer::SGD);
	uint8 Loss = static_cast<uint8>(ENNLossType::No_clipping);
	float Clipping = 1.0f;
	uint8 Dueling = 0;
	TArray<float> Weights = { 0.25f };
	TArray<int32> WeightOffsets = { 0 };
	TArray<float> Biases = { 0.1f };
	TArray<int32> BiasOffsets = { 0 };
	TArray<float> EmptyOptimizerState;
	int32 OptimizerStep = 0;
	Archive << Version;
	Archive << NumLayers;
	Archive << Sizes;
	Archive << Activations;
	Archive << Optimizer;
	Archive << Loss;
	Archive << Clipping;
	Archive << Dueling;
	Archive << Weights;
	Archive << WeightOffsets;
	Archive << Biases;
	Archive << BiasOffsets;
	Archive << EmptyOptimizerState;
	Archive << EmptyOptimizerState;
	Archive << EmptyOptimizerState;
	Archive << EmptyOptimizerState;
	Archive << OptimizerStep;
	const bool bSaved = FFileHelper::SaveArrayToFile(Archive, *FullPath);
	Archive.FlushCache();
	Archive.Empty();
	if (!TestTrue(TEXT("Handcrafted v3 model is written"), bSaved))
	{
		return false;
	}

	UNeuralNetwork* Loaded = NewObject<UNeuralNetwork>(GetTransientPackage());
	const bool bLoaded = Loaded->LoadModel(RelativePath);
	IFileManager::Get().Delete(*FullPath, false, true, true);
	if (!TestTrue(TEXT("Legacy v3 model still loads"), bLoaded))
	{
		return false;
	}
	TestFalse(TEXT("Legacy v3 model defaults to non-noisy"), Loaded->IsNoisy());
	TestFalse(TEXT("Legacy v3 dueling flag remains false"), Loaded->IsDuelingHead());
	const TArray<float> Prediction = Loaded->Predict({ 2.0f });
	if (TestEqual(TEXT("Legacy model predicts one value"), Prediction.Num(), 1))
	{
		TestEqual(TEXT("Legacy v3 parameters were read at the historical offsets"), Prediction[0], 0.6f, 1.e-6f);
	}
	return true;
}

// C51 Bellman projection must distribute mass exactly on a {-1, 0, 1} support.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLCategoricalProjectionTest,
	"DeepRL.Distributional.CategoricalProjection",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLCategoricalProjectionTest::RunTest(const FString& Parameters)
{
	const TArray<float> Support = { -1.0f, 0.0f, 1.0f };

	const auto SumOf = [](const TArray<float>& Distribution)
	{
		float Sum = 0.0f;
		for (const float P : Distribution)
		{
			Sum += P;
		}
		return Sum;
	};

	// An exact terminal atom receives all mass.
	TArray<float> Projected = UDeepQLearningAgent::ProjectCategoricalDistribution(0.0f, 0.99f, true, TArray<float>(), Support);
	if (!TestEqual(TEXT("Projection has one entry per atom"), Projected.Num(), 3))
	{
		return false;
	}
	TestEqual(TEXT("Terminal R=0: all mass on the middle atom"), Projected[1], 1.0f, 1.e-4f);
	TestEqual(TEXT("Terminal R=0: mass conserved"), SumOf(Projected), 1.0f, 1.e-4f);

	// A terminal reward between atoms splits mass linearly.
	Projected = UDeepQLearningAgent::ProjectCategoricalDistribution(0.5f, 0.99f, true, TArray<float>(), Support);
	TestEqual(TEXT("Terminal R=0.5: half mass on z=0"), Projected[1], 0.5f, 1.e-4f);
	TestEqual(TEXT("Terminal R=0.5: half mass on z=1"), Projected[2], 0.5f, 1.e-4f);

	// An out-of-support terminal reward clamps to the extreme atom.
	Projected = UDeepQLearningAgent::ProjectCategoricalDistribution(10.0f, 0.99f, true, TArray<float>(), Support);
	TestEqual(TEXT("Terminal R=10: clamped to top atom"), Projected[2], 1.0f, 1.e-4f);
	Projected = UDeepQLearningAgent::ProjectCategoricalDistribution(-10.0f, 0.99f, true, TArray<float>(), Support);
	TestEqual(TEXT("Terminal R=-10: clamped to bottom atom"), Projected[0], 1.0f, 1.e-4f);

	// Non-terminal gamma=1 and R=0 reproduces the next distribution exactly.
	const TArray<float> MiddleOnly = { 0.0f, 1.0f, 0.0f };
	Projected = UDeepQLearningAgent::ProjectCategoricalDistribution(0.0f, 1.0f, false, MiddleOnly, Support);
	TestEqual(TEXT("Identity projection preserves the distribution"), Projected[1], 1.0f, 1.e-4f);

	// A non-terminal gamma=0.5 projection contracts extreme mass toward the center.
	// Tz = {-0.5, +0.5} => m = [0.25, 0.5, 0.25].
	const TArray<float> Extremes = { 0.5f, 0.0f, 0.5f };
	Projected = UDeepQLearningAgent::ProjectCategoricalDistribution(0.0f, 0.5f, false, Extremes, Support);
	TestEqual(TEXT("Contraction: mass on z=-1"), Projected[0], 0.25f, 1.e-4f);
	TestEqual(TEXT("Contraction: mass on z=0"), Projected[1], 0.5f, 1.e-4f);
	TestEqual(TEXT("Contraction: mass on z=1"), Projected[2], 0.25f, 1.e-4f);
	TestEqual(TEXT("Contraction: mass conserved"), SumOf(Projected), 1.0f, 1.e-4f);

	return true;
}

// The C51 head is transparent, trains only the selected action, and rejects scalar training paths.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLDistributionalHeadTest,
	"DeepRL.Distributional.HeadTransparencyAndTraining",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLDistributionalHeadTest::RunTest(const FString& Parameters)
{
	AddExpectedError(TEXT("TrainOnQBatch: Distributional"), EAutomationExpectedErrorFlags::Contains, 1);
	AddExpectedError(TEXT("Backpropagate: Distributional"), EAutomationExpectedErrorFlags::Contains, 1);

	const TArray<int32> LayerSizes = { 1, 2 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::Linear };
	UNeuralNetwork* Network = NewObject<UNeuralNetwork>(GetTransientPackage());
	Network->CreateNeuralNetworkEx(LayerSizes.Num(), LayerSizes, Activations,
		ENNOptimizer::SGD, ENNWeightInit::Uniform, ENNLossType::Huber_loss, 1.0f,
		/*bDueling*/ false, /*bNoisy*/ false, 0.5f,
		/*bDistributional*/ true, /*NumAtoms*/ 5, /*VMin*/ -2.0f, /*VMax*/ 2.0f);

	TestTrue(TEXT("Network reports distributional head"), Network->IsDistributional());
	TestEqual(TEXT("Atom count exposed"), Network->GetNumAtoms(), 5);
	TestEqual(TEXT("Output size stays the action count (head is transparent)"), Network->GetOutputLayerSize(), 2);

	const TArray<float> Input = { 1.0f };
	const TArray<float> Before = Network->Predict(Input);
	if (!TestEqual(TEXT("Predict returns one Q-value per action"), Before.Num(), 2))
	{
		return false;
	}
	TestTrue(TEXT("Q-values live inside the support"), Before[0] >= -2.0f && Before[0] <= 2.0f && Before[1] >= -2.0f && Before[1] <= 2.0f);

	TArray<float> FlatProbabilities;
	if (!TestTrue(TEXT("PredictDistributions succeeds"), Network->PredictDistributions(Input, FlatProbabilities)))
	{
		return false;
	}
	if (!TestEqual(TEXT("One probability per (action, atom)"), FlatProbabilities.Num(), 10))
	{
		return false;
	}
	for (int32 a = 0; a < 2; ++a)
	{
		float Sum = 0.0f;
		for (int32 i = 0; i < 5; ++i)
		{
			const float P = FlatProbabilities[a * 5 + i];
			TestTrue(TEXT("Probabilities are non-negative"), P >= 0.0f);
			Sum += P;
		}
		TestEqual(FString::Printf(TEXT("Action %d distribution sums to 1"), a), Sum, 1.0f, 1.e-3f);
	}

	// Train action zero toward z=+2 while action one remains exactly unchanged.
	const TArray<float> TopAtomTarget = { 0.0f, 0.0f, 0.0f, 0.0f, 1.0f };
	const TArray<float> NoWeights;
	float FirstKL = -1.0f;
	float LastKL = -1.0f;
	for (int32 Step = 0; Step < 200; ++Step)
	{
		const TArray<float> KLs = Network->TrainOnDistributionalQBatch({ { 1.0f } }, { 0 }, { TopAtomTarget }, NoWeights, 0.5f);
		if (!TestEqual(TEXT("One KL per sample"), KLs.Num(), 1))
		{
			return false;
		}
		if (Step == 0)
		{
			FirstKL = KLs[0];
		}
		LastKL = KLs[0];
	}

	const TArray<float> After = Network->Predict(Input);
	TestTrue(TEXT("Trained action's expected return rises toward the top atom"), After[0] > 1.0f);
	TestEqual(TEXT("Untrained action is bit-identical"), After[1], Before[1], 0.0f);
	TestTrue(TEXT("Cross-entropy loss decreases during training"), LastKL < FirstKL);

	// Scalar paths reject a distributional network with expected errors.
	const TArray<float> ScalarRejection = Network->TrainOnQBatch({ { 1.0f } }, { 0 }, { 1.0f }, NoWeights, 0.1f);
	TestEqual(TEXT("TrainOnQBatch rejects distributional networks"), ScalarRejection.Num(), 0);
	const TArray<float> QBefore = Network->Predict(Input);
	Network->Backpropagate(Input, { 0.0f, 0.0f }, 0.1f);
	const TArray<float> QAfter = Network->Predict(Input);
	TestEqual(TEXT("Backpropagate leaves distributional networks unchanged"), QAfter[0], QBefore[0], 0.0f);

	return true;
}

// C51 plus Dueling combines per atom, returns valid distributions, and trains selected expectations.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLDistributionalDuelingTest,
	"DeepRL.Distributional.DuelingComposition",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLDistributionalDuelingTest::RunTest(const FString& Parameters)
{
	const TArray<int32> LayerSizes = { 2, 2 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::Linear };
	UNeuralNetwork* Network = NewObject<UNeuralNetwork>(GetTransientPackage());
	Network->CreateNeuralNetworkEx(LayerSizes.Num(), LayerSizes, Activations,
		ENNOptimizer::SGD, ENNWeightInit::Uniform, ENNLossType::Huber_loss, 1.0f,
		/*bDueling*/ true, /*bNoisy*/ false, 0.5f,
		/*bDistributional*/ true, /*NumAtoms*/ 5, /*VMin*/ -2.0f, /*VMax*/ 2.0f);

	TestTrue(TEXT("Dueling + distributional heads coexist"), Network->IsDistributional() && Network->IsDuelingHead());
	TestEqual(TEXT("Output size stays the action count"), Network->GetOutputLayerSize(), 2);

	const TArray<float> Input = { 0.5f, -0.5f };
	TArray<float> FlatProbabilities;
	if (!TestTrue(TEXT("PredictDistributions succeeds"), Network->PredictDistributions(Input, FlatProbabilities)))
	{
		return false;
	}
	if (!TestEqual(TEXT("One probability per (action, atom)"), FlatProbabilities.Num(), 10))
	{
		return false;
	}
	for (int32 a = 0; a < 2; ++a)
	{
		float Sum = 0.0f;
		for (int32 i = 0; i < 5; ++i)
		{
			Sum += FlatProbabilities[a * 5 + i];
		}
		TestEqual(FString::Printf(TEXT("Action %d distribution sums to 1"), a), Sum, 1.0f, 1.e-3f);
	}

	const TArray<float> Before = Network->Predict(Input);
	const TArray<float> TopAtomTarget = { 0.0f, 0.0f, 0.0f, 0.0f, 1.0f };
	const TArray<float> NoWeights;
	for (int32 Step = 0; Step < 100; ++Step)
	{
		Network->TrainOnDistributionalQBatch({ Input }, { 0 }, { TopAtomTarget }, NoWeights, 0.5f);
	}
	const TArray<float> After = Network->Predict(Input);
	TestTrue(TEXT("Trained action's expected return rises"), After[0] > Before[0] + 0.5f);

	TestTrue(TEXT("Distributions remain valid after training"), Network->PredictDistributions(Input, FlatProbabilities));
	float SumAfter = 0.0f;
	for (int32 i = 0; i < 5; ++i)
	{
		SumAfter += FlatProbabilities[i];
	}
	TestEqual(TEXT("Trained action distribution still sums to 1"), SumAfter, 1.0f, 1.e-3f);

	return true;
}

// C51 serialization preserves flags, atoms, support, and bit-exact predictions.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLDistributionalRoundtripTest,
	"DeepRL.Distributional.SaveLoadRoundtrip",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLDistributionalRoundtripTest::RunTest(const FString& Parameters)
{
	const TArray<int32> LayerSizes = { 2, 4, 3 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::ReLU, ENNActivationFunction::Linear };
	UNeuralNetwork* Source = NewObject<UNeuralNetwork>(GetTransientPackage());
	Source->CreateNeuralNetworkEx(LayerSizes.Num(), LayerSizes, Activations,
		ENNOptimizer::Adam, ENNWeightInit::He, ENNLossType::Huber_loss, 1.0f,
		/*bDueling*/ false, /*bNoisy*/ false, 0.5f,
		/*bDistributional*/ true, /*NumAtoms*/ 7, /*VMin*/ -3.0f, /*VMax*/ 3.0f);

	const TArray<float> Input = { 0.3f, -0.7f };
	const TArray<float> NoWeights;
	TArray<float> Target;
	Target.Init(0.0f, 7);
	Target[5] = 1.0f;
	Source->TrainOnDistributionalQBatch({ Input }, { 1 }, { Target }, NoWeights, 0.01f);
	Source->TrainOnDistributionalQBatch({ Input }, { 1 }, { Target }, NoWeights, 0.01f);

	const TArray<float> ExpectedPrediction = Source->Predict(Input);
	TArray<float> ExpectedProbabilities;
	if (!TestTrue(TEXT("Source PredictDistributions succeeds"), Source->PredictDistributions(Input, ExpectedProbabilities)))
	{
		return false;
	}

	const FString RelativePath = TEXT("Tests/DeepRL_DistributionalRoundtrip.model");
	if (!TestTrue(TEXT("SaveModel succeeds"), Source->SaveModel(RelativePath)))
	{
		return false;
	}

	UNeuralNetwork* Loaded = NewObject<UNeuralNetwork>(GetTransientPackage());
	const bool bLoaded = Loaded->LoadModel(RelativePath);

	const FString FullPath = FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() + TEXT("Models/") + RelativePath);
	IFileManager::Get().Delete(*FullPath, false, true, true);

	if (!TestTrue(TEXT("LoadModel succeeds on v6 data"), bLoaded))
	{
		return false;
	}
	TestTrue(TEXT("Distributional flag survives serialization"), Loaded->IsDistributional());
	TestEqual(TEXT("Atom count preserved"), Loaded->GetNumAtoms(), 7);
	const TArray<float>& LoadedSupport = Loaded->GetAtomSupport();
	if (TestEqual(TEXT("Support rebuilt with the right size"), LoadedSupport.Num(), 7))
	{
		TestEqual(TEXT("Support lower bound preserved"), LoadedSupport[0], -3.0f, 1.e-5f);
		TestEqual(TEXT("Support upper bound preserved"), LoadedSupport[6], 3.0f, 1.e-5f);
	}

	const TArray<float> LoadedPrediction = Loaded->Predict(Input);
	if (!TestEqual(TEXT("Loaded net predicts 3 Q-values"), LoadedPrediction.Num(), 3))
	{
		return false;
	}
	for (int32 a = 0; a < 3; ++a)
	{
		TestEqual(FString::Printf(TEXT("Q-value identical after roundtrip (%d)"), a), LoadedPrediction[a], ExpectedPrediction[a]);
	}
	TArray<float> LoadedProbabilities;
	if (TestTrue(TEXT("Loaded PredictDistributions succeeds"), Loaded->PredictDistributions(Input, LoadedProbabilities))
		&& TestEqual(TEXT("Probability count preserved"), LoadedProbabilities.Num(), ExpectedProbabilities.Num()))
	{
		for (int32 i = 0; i < LoadedProbabilities.Num(); ++i)
		{
			if (LoadedProbabilities[i] != ExpectedProbabilities[i])
			{
				AddError(FString::Printf(TEXT("Probability %d differs after roundtrip"), i));
				break;
			}
		}
	}

	const TArray<float> PostTrainKL = Loaded->TrainOnDistributionalQBatch({ Input }, { 0 }, { Target }, NoWeights, 0.01f);
	TestEqual(TEXT("Loaded distributional network still trains"), PostTrainKL.Num(), 1);

	return true;
}

// End-to-end C51 agent learns the trivial bandit.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLDistributionalBanditTest,
	"DeepRL.Agent.DistributionalBanditConvergence",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLDistributionalBanditTest::RunTest(const FString& Parameters)
{
	UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
	// Configure structural C51 before InitializeAgent with support around actual returns.
	Agent->bUseDistributionalRL = true;
	Agent->DistributionalAtoms = 21;
	Agent->DistributionalVMin = -2.0f;
	Agent->DistributionalVMax = 2.0f;

	const TArray<int32> LayerSizes = { 1, 8, 2 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear };
	Agent->InitializeAgent(LayerSizes, Activations, ENNOptimizer::Adam,
		/*LearningRate*/ 0.01f, /*Gamma*/ 0.99f,
		/*EpsilonStart*/ 1.0f, /*EpsilonEnd*/ 0.1f, /*EpsilonDecay*/ 0.99f,
		/*BatchSize*/ 16, /*ReplayBufferSize*/ 256, /*TargetUpdateFrequency*/ 10, /*MinExperienceToTrain*/ 16,
		ENNWeightInit::He, ENNLossType::Huber_loss, /*GradientClipping*/ 1.0f, /*Tau*/ 0.005f,
		/*UseRewardClipping*/ false, /*RewardClipMin*/ -1.0f, /*RewardClipMax*/ 1.0f);

	const TArray<float> State = { 1.0f };
	for (int32 i = 0; i < 40; ++i)
	{
		const int32 Action = i % 2;
		Agent->StoreTransition(State, Action, (Action == 0) ? 1.0f : 0.0f, State, true);
	}
	for (int32 i = 0; i < 500; ++i)
	{
		if (!Agent->TrainAgent())
		{
			AddError(TEXT("TrainAgent unexpectedly returned false during distributional bandit training."));
			return false;
		}
	}

	Agent->SetEpsilon(0.0f);
	TArray<float> QValues;
	const int32 GreedyAction = Agent->SelectAction(State, QValues);
	if (!TestEqual(TEXT("Two Q-values exposed (distributional head is transparent)"), QValues.Num(), 2))
	{
		return false;
	}
	TestEqual(TEXT("Distributional agent picks the rewarding action"), GreedyAction, 0);
	TestTrue(TEXT("Q(a0) clearly above Q(a1)"), QValues[0] > QValues[1] + 0.2f);
	TestEqual(TEXT("Q(a0) close to 1.0"), QValues[0], 1.0f, 0.3f);
	TestEqual(TEXT("Q(a1) close to 0.0"), QValues[1], 0.0f, 0.3f);

	return true;
}

// Full Rainbow composes all six components: Double, Dueling, Noisy, C51, n-step, and PER.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLFullRainbowSmokeTest,
	"DeepRL.Agent.FullRainbowSmoke",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLFullRainbowSmokeTest::RunTest(const FString& Parameters)
{
	UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());

	// Configure structural components through ConfigureRainbow before InitializeAgent.
	Agent->ConfigureRainbow(
		/*bUseDoubleDQN*/ true,
		/*bUseDuelingArchitecture*/ true,
		/*bUseNoisyNetworks*/ true,
		/*bUseDistributionalRL*/ true,
		/*NStepReturns*/ 3,
		/*bUsePrioritizedReplay*/ true,
		/*PriorityAlpha*/ 0.6f,
		/*PriorityBetaStart*/ 0.4f,
		/*PriorityBetaIncrement*/ 0.0001f,
		/*NoisySigma0*/ 0.5f,
		/*DistributionalAtoms*/ 11,
		/*DistributionalVMin*/ -5.0f,
		/*DistributionalVMax*/ 5.0f);

	const TArray<int32> LayerSizes = { 1, 8, 2 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear };
	Agent->InitializeAgent(LayerSizes, Activations, ENNOptimizer::Adam,
		0.01f, 0.9f, 1.0f, 0.1f, 0.99f,
		/*BatchSize*/ 8, /*ReplayBufferSize*/ 128, 10, /*MinExperienceToTrain*/ 8,
		ENNWeightInit::He, ENNLossType::Huber_loss, 1.0f, 0.005f, false, -1.0f, 1.0f);

	TestEqual(TEXT("Noisy mode forces epsilon to 0"), Agent->GetEpsilon(), 0.0f);

	for (int32 Episode = 0; Episode < 6; ++Episode)
	{
		for (int32 Step = 0; Step < 10; ++Step)
		{
			const TArray<float> State = { static_cast<float>(Step) / 10.0f };
			const TArray<float> NextState = { static_cast<float>(Step + 1) / 10.0f };
			Agent->StoreTransition(State, Step % 2, 0.1f, NextState, Step == 9);
		}
	}
	TestTrue(TEXT("n-step aggregation filled the buffer"), Agent->GetReplayBufferSize() >= 8);

	const float BetaBefore = Agent->CurrentPriorityBeta;
	for (int32 i = 0; i < 20; ++i)
	{
		if (!TestTrue(TEXT("TrainAgent succeeds with the full Rainbow stack"), Agent->TrainAgent()))
		{
			return false;
		}
	}
	TestTrue(TEXT("Beta anneals during prioritized training"), Agent->CurrentPriorityBeta > BetaBefore);

	TArray<float> QValues;
	const int32 Action = Agent->SelectAction({ 0.5f }, QValues);
	TestTrue(TEXT("SelectAction returns a valid action"), Action >= 0 && Action < 2);
	TestEqual(TEXT("Q-values exposed for both actions"), QValues.Num(), 2);

	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLDDPGInputGradientTest,
	"DeepRL.DDPG.ComputeInputGradient",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLDDPGInputGradientTest::RunTest(const FString& Parameters)
{
	UNeuralNetwork* Network = DeepRLTestHelpers::MakeNetwork(
		{ 2, 1 }, { ENNActivationFunction::Linear }, ENNOptimizer::SGD,
		ENNWeightInit::Uniform, ENNLossType::No_clipping, 1.0f);
	Network->SetMeanWeight(0, 0, 0, 2.0f);
	Network->SetMeanWeight(0, 0, 1, -3.0f);
	Network->SetMeanBias(0, 0, 0.5f);

	const TArray<float> Gradient = Network->ComputeInputGradient({ 0.25f, -0.5f }, { 1.0f });
	if (!TestEqual(TEXT("One gradient per input"), Gradient.Num(), 2))
	{
		return false;
	}
	TestEqual(TEXT("dQ/dInput[0] equals its linear weight"), Gradient[0], 2.0f, 1.e-6f);
	TestEqual(TEXT("dQ/dInput[1] equals its linear weight"), Gradient[1], -3.0f, 1.e-6f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLDDPGPolicyAscentTest,
	"DeepRL.DDPG.PolicyGradientAscentSign",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLDDPGPolicyAscentTest::RunTest(const FString& Parameters)
{
	UNeuralNetwork* ActorNetwork = DeepRLTestHelpers::MakeNetwork(
		{ 1, 1 }, { ENNActivationFunction::Tanh }, ENNOptimizer::SGD,
		ENNWeightInit::Uniform, ENNLossType::No_clipping, 1.0f);
	UNeuralNetwork* CriticNetwork = DeepRLTestHelpers::MakeNetwork(
		{ 2, 1 }, { ENNActivationFunction::Linear }, ENNOptimizer::SGD,
		ENNWeightInit::Uniform, ENNLossType::No_clipping, 1.0f);
	ActorNetwork->SetMeanWeight(0, 0, 0, 0.0f);
	ActorNetwork->SetMeanBias(0, 0, 0.0f);
	CriticNetwork->SetMeanWeight(0, 0, 0, 0.0f);
	CriticNetwork->SetMeanWeight(0, 0, 1, 1.0f);
	CriticNetwork->SetMeanBias(0, 0, 0.0f);

	const TArray<float> State = { 1.0f };
	const float QBefore = CriticNetwork->Predict({ State[0], ActorNetwork->Predict(State)[0] })[0];
	for (int32 Step = 0; Step < 8; ++Step)
	{
		const TArray<float> Action = ActorNetwork->Predict(State);
		const TArray<float> InputGradient = CriticNetwork->ComputeInputGradient(
			{ State[0], Action[0] }, { 1.0f });
		ActorNetwork->TrainWithOutputGradientBatch({ State }, { { InputGradient[1] } }, 0.05f);
	}
	const float QAfter = CriticNetwork->Predict({ State[0], ActorNetwork->Predict(State)[0] })[0];
	TestTrue(TEXT("Positive dQ/da makes Q(s, mu(s)) increase"), QAfter > QBefore + 0.1f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLDDPGCriticTargetTest,
	"DeepRL.DDPG.CriticTargetDoneMask",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLDDPGCriticTargetTest::RunTest(const FString& Parameters)
{
	TestEqual(TEXT("Non-terminal target bootstraps"),
		UDDPGAgent::ComputeCriticTarget(2.0f, false, 0.9f, 4.0f), 5.6f, 1.e-6f);
	TestEqual(TEXT("Terminal target is reward only"),
		UDDPGAgent::ComputeCriticTarget(2.0f, true, 0.9f, 4.0f), 2.0f, 1.e-6f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLDDPGCriticRegressionTest,
	"DeepRL.DDPG.CriticRegressionConvergence",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLDDPGCriticRegressionTest::RunTest(const FString& Parameters)
{
	UNeuralNetwork* CriticNetwork = DeepRLTestHelpers::MakeNetwork(
		{ 2, 1 }, { ENNActivationFunction::Linear }, ENNOptimizer::SGD,
		ENNWeightInit::Uniform, ENNLossType::No_clipping, 1.0f);
	const TArray<TArray<float>> Inputs = { { 0.5f, -0.25f }, { 0.5f, -0.25f },
		{ 0.5f, -0.25f }, { 0.5f, -0.25f } };
	const TArray<TArray<float>> Targets = { { 2.5f }, { 2.5f }, { 2.5f }, { 2.5f } };
	for (int32 Step = 0; Step < 150; ++Step)
	{
		const TArray<float> Errors = CriticNetwork->TrainRegressionBatch(Inputs, Targets, {}, 0.05f);
		if (!TestEqual(TEXT("Regression returns one error per sample"), Errors.Num(), Inputs.Num()))
		{
			return false;
		}
	}
	const TArray<float> Prediction = CriticNetwork->Predict(Inputs[0]);
	TestEqual(TEXT("Critic converges to fixed scalar target"), Prediction[0], 2.5f, 0.01f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLDDPGActionBoundsTest,
	"DeepRL.DDPG.ActionBoundsNoiseAndNormalization",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLDDPGActionBoundsTest::RunTest(const FString& Parameters)
{
	FMath::RandInit(2026);
	UDDPGAgent* Agent = NewObject<UDDPGAgent>(GetTransientPackage());
	Agent->InitializeAgent(
		{ 2, 8, 2 }, { 4, 8, 1 },
		{ ENNActivationFunction::ReLU, ENNActivationFunction::Tanh },
		{ ENNActivationFunction::ReLU, ENNActivationFunction::Linear },
		{ -2.0f, 10.0f }, { 3.0f, 20.0f }, ENNOptimizer::Adam,
		0.001f, 0.001f, 0.99f, 0.005f, 4, 32, 4, 0.3f);
	const TArray<float> State = { 0.25f, -0.5f };
	const TArray<float> DeterministicA = Agent->SelectAction(State, false);
	const TArray<float> DeterministicB = Agent->SelectAction(State, false);
	if (!TestEqual(TEXT("Action has ActionDim components"), DeterministicA.Num(), 2))
	{
		return false;
	}
	TestEqual(TEXT("Noise-free action 0 is deterministic"), DeterministicA[0], DeterministicB[0], 0.0f);
	TestEqual(TEXT("Noise-free action 1 is deterministic"), DeterministicA[1], DeterministicB[1], 0.0f);

	bool bNoiseVaries = false;
	for (int32 Draw = 0; Draw < 8; ++Draw)
	{
		const TArray<float> NoisyAction = Agent->SelectAction(State, true);
		TestTrue(TEXT("Noisy action 0 stays bounded"), NoisyAction[0] >= -2.0f && NoisyAction[0] <= 3.0f);
		TestTrue(TEXT("Noisy action 1 stays bounded"), NoisyAction[1] >= 10.0f && NoisyAction[1] <= 20.0f);
		bNoiseVaries = bNoiseVaries || FMath::Abs(NoisyAction[0] - DeterministicA[0]) > 1.e-5f
			|| FMath::Abs(NoisyAction[1] - DeterministicA[1]) > 1.e-5f;
	}
	TestTrue(TEXT("Gaussian exploration changes at least one action"), bNoiseVaries);

	const TArray<float> RealAction = { -1.0f, 17.5f };
	const TArray<float> Normalized = Agent->NormalizeActionForNetwork(RealAction);
	const TArray<float> Roundtrip = Agent->ScaleActionToEnvironment(Normalized);
	TestEqual(TEXT("Scale/normalize roundtrip action 0"), Roundtrip[0], RealAction[0], 1.e-6f);
	TestEqual(TEXT("Scale/normalize roundtrip action 1"), Roundtrip[1], RealAction[1], 1.e-6f);
	Agent->StoreTransition(State, RealAction, 1.0f, State, false);
	TArray<float> StoredAction;
	TestTrue(TEXT("The stored step can be read back"), Agent->GetExperienceStore().CopyAction(0, StoredAction) && StoredAction.Num() == 2);
	TestEqual(TEXT("Replay stores normalized action 0"), StoredAction[0], Normalized[0], 1.e-6f);
	TestEqual(TEXT("Replay stores normalized action 1"), StoredAction[1], Normalized[1], 1.e-6f);

	Agent->SetEvaluationMode(true);
	const TArray<float> EvaluationAction = Agent->SelectAction(State, true);
	TestEqual(TEXT("Evaluation mode disables noise 0"), EvaluationAction[0], DeterministicA[0], 0.0f);
	TestEqual(TEXT("Evaluation mode disables noise 1"), EvaluationAction[1], DeterministicA[1], 0.0f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLDDPGSaveLoadTest,
	"DeepRL.DDPG.SaveLoadRoundtrip",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLDDPGSaveLoadTest::RunTest(const FString& Parameters)
{
	FMath::RandInit(77);
	UDDPGAgent* Source = NewObject<UDDPGAgent>(GetTransientPackage());
	Source->InitializeAgent(
		{ 1, 8, 1 }, { 2, 8, 1 },
		{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Tanh },
		{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
		{ -1.0f }, { 1.0f }, ENNOptimizer::Adam,
		0.002f, 0.005f, 0.95f, 0.01f, 8, 64, 8, 0.1f);
	const TArray<float> State = { 1.0f };
	for (int32 Index = 0; Index < 32; ++Index)
	{
		const float Action = -1.0f + 2.0f * static_cast<float>(Index) / 31.0f;
		Source->StoreTransition(State, { Action }, -FMath::Square(Action - 0.25f), State, true);
	}
	for (int32 Step = 0; Step < 20; ++Step)
	{
		if (!TestTrue(TEXT("Source trains before save"), Source->TrainAgent()))
		{
			return false;
		}
	}
	const TArray<float> ActorPrediction = Source->GetActorNetwork()->Predict(State);
	const TArray<float> CriticInput = { State[0], ActorPrediction[0] };
	const TArray<float> CriticPrediction = Source->GetCriticNetwork()->Predict(CriticInput);

	const FString RelativePath = TEXT("Tests/DDPG_Roundtrip.agent");
	if (!TestTrue(TEXT("SaveAgent succeeds"), Source->SaveAgent(RelativePath)))
	{
		return false;
	}
	UDDPGAgent* Loaded = NewObject<UDDPGAgent>(GetTransientPackage());
	const bool bLoaded = Loaded->LoadAgent(RelativePath);

	const FString BasePath = FPaths::ConvertRelativePathToFull(
		FPaths::ProjectSavedDir() / TEXT("Models") / RelativePath);
	IFileManager::Get().Delete(*(BasePath + TEXT(".actor")), false, true, true);
	IFileManager::Get().Delete(*(BasePath + TEXT(".critic")), false, true, true);
	IFileManager::Get().Delete(*(BasePath + TEXT(".ddpg")), false, true, true);
	if (!TestTrue(TEXT("LoadAgent succeeds without prior initialization"), bLoaded))
	{
		return false;
	}

	const TArray<float> LoadedActorPrediction = Loaded->GetActorNetwork()->Predict(State);
	const TArray<float> LoadedCriticPrediction = Loaded->GetCriticNetwork()->Predict(CriticInput);
	TestEqual(TEXT("Actor prediction is identical after load"), LoadedActorPrediction[0], ActorPrediction[0], 0.0f);
	TestEqual(TEXT("Critic prediction is identical after load"), LoadedCriticPrediction[0], CriticPrediction[0], 0.0f);
	TestEqual(TEXT("Continuous replay buffer is restored"), Loaded->GetReplayBufferSize(), Source->GetReplayBufferSize());
	TestTrue(TEXT("Loaded actor and critic remain trainable"), Loaded->TrainAgent());
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLDDPGEndToEndTest,
	"DeepRL.DDPG.ContinuousBanditConvergence",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLDDPGEndToEndTest::RunTest(const FString& Parameters)
{
	FMath::RandInit(1337);
	UDDPGAgent* Agent = NewObject<UDDPGAgent>(GetTransientPackage());
	Agent->InitializeAgent(
		{ 1, 16, 16, 1 }, { 2, 32, 32, 1 },
		{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Leaky_relu, ENNActivationFunction::Tanh },
		{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
		{ -1.0f }, { 1.0f }, ENNOptimizer::Adam,
		0.001f, 0.005f, 0.99f, 0.01f, 64, 1024, 64, 0.0f);

	const TArray<float> State = { 1.0f };
	const float OptimalAction = 0.35f;
	for (int32 Index = 0; Index < 512; ++Index)
	{
		const float Action = -1.0f + 2.0f * static_cast<float>(Index % 256) / 255.0f;
		const float Reward = -FMath::Square(Action - OptimalAction);
		Agent->StoreTransition(State, { Action }, Reward, State, true);
	}
	for (int32 Step = 0; Step < 2500; ++Step)
	{
		if (!Agent->TrainAgent())
		{
			AddError(TEXT("DDPG TrainAgent unexpectedly failed during continuous convergence test."));
			return false;
		}
	}
	Agent->SetEvaluationMode(true);
	const TArray<float> LearnedAction = Agent->SelectAction(State, true);
	if (!TestEqual(TEXT("Learned policy emits one continuous action"), LearnedAction.Num(), 1))
	{
		return false;
	}
	TestEqual(TEXT("Actor converges near the continuous optimum"), LearnedAction[0], OptimalAction, 0.12f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLTD3TargetAndSmoothingTest,
	"DeepRL.TD3.TwinTargetAndPolicySmoothing",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLTD3TargetAndSmoothingTest::RunTest(const FString& Parameters)
{
	TestEqual(TEXT("TD3 target uses the smaller target critic"),
		UTD3Agent::ComputeTwinCriticTarget(1.0f, false, 0.9f, 4.0f, 2.0f), 2.8f, 1.e-6f);
	TestEqual(TEXT("TD3 terminal target masks both critics"),
		UTD3Agent::ComputeTwinCriticTarget(1.0f, true, 0.9f, 4.0f, 2.0f), 1.0f, 1.e-6f);

	const TArray<float> Smoothed = UTD3Agent::ApplyTargetPolicySmoothing(
		{ 0.9f, -0.9f, 0.0f }, { 0.5f, -0.5f, 0.1f }, 0.2f);
	if (!TestEqual(TEXT("Smoothing preserves ActionDim"), Smoothed.Num(), 3))
	{
		return false;
	}
	TestEqual(TEXT("Positive target noise is clipped then action-bounded"), Smoothed[0], 1.0f, 1.e-6f);
	TestEqual(TEXT("Negative target noise is clipped then action-bounded"), Smoothed[1], -1.0f, 1.e-6f);
	TestEqual(TEXT("Noise below the clip is unchanged"), Smoothed[2], 0.1f, 1.e-6f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLTD3TwinCriticTrainingTest,
	"DeepRL.TD3.TwinCriticsTrain",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLTD3TwinCriticTrainingTest::RunTest(const FString& Parameters)
{
	FMath::RandInit(3101);
	UTD3Agent* Agent = NewObject<UTD3Agent>(GetTransientPackage());
	// The inherited DDPG initializer must build a complete TD3 agent through virtual dispatch.
	Agent->InitializeAgent(
		{ 1, 1 }, { 2, 1 },
		{ ENNActivationFunction::Tanh }, { ENNActivationFunction::Linear },
		{ -1.0f }, { 1.0f }, ENNOptimizer::SGD,
		0.01f, 0.05f, 0.99f, 0.01f, 4, 32, 4, 0.0f);
	if (!TestNotNull(TEXT("Inherited initializer creates critic 2"), Agent->GetCritic2Network()))
	{
		return false;
	}
	for (UNeuralNetwork* Network : { Agent->GetCriticNetwork(), Agent->GetCritic2Network() })
	{
		Network->SetMeanWeight(0, 0, 0, 0.0f);
		Network->SetMeanWeight(0, 0, 1, 0.0f);
		Network->SetMeanBias(0, 0, 0.0f);
	}
	const TArray<float> State = { 1.0f };
	const TArray<float> CriticInput = { 1.0f, 0.5f };
	for (int32 Index = 0; Index < 4; ++Index)
	{
		Agent->StoreTransition(State, { 0.5f }, 1.0f, State, true);
	}
	const float Q1Before = Agent->GetCriticNetwork()->Predict(CriticInput)[0];
	const float Q2Before = Agent->GetCritic2Network()->Predict(CriticInput)[0];
	if (!TestTrue(TEXT("TD3 training step succeeds"), Agent->TrainAgent()))
	{
		return false;
	}
	const float Q1After = Agent->GetCriticNetwork()->Predict(CriticInput)[0];
	const float Q2After = Agent->GetCritic2Network()->Predict(CriticInput)[0];
	TestTrue(TEXT("Critic 1 moves toward the terminal reward"), Q1After > Q1Before);
	TestTrue(TEXT("Critic 2 moves toward the terminal reward"), Q2After > Q2Before);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLTD3DelayedPolicyTest,
	"DeepRL.TD3.DelayedPolicyUpdate",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLTD3DelayedPolicyTest::RunTest(const FString& Parameters)
{
	FMath::RandInit(3102);
	UTD3Agent* Agent = NewObject<UTD3Agent>(GetTransientPackage());
	Agent->InitializeTD3Agent(
		{ 1, 1 }, { 2, 1 },
		{ ENNActivationFunction::Tanh }, { ENNActivationFunction::Linear },
		{ -1.0f }, { 1.0f }, ENNOptimizer::SGD,
		0.05f, 0.01f, 0.99f, 0.01f, 4, 32, 4, 0.0f,
		0.0f, 0.0f, 2);
	Agent->GetActorNetwork()->SetMeanWeight(0, 0, 0, 0.0f);
	Agent->GetActorNetwork()->SetMeanBias(0, 0, 0.0f);
	Agent->GetCriticNetwork()->SetMeanWeight(0, 0, 0, 0.0f);
	Agent->GetCriticNetwork()->SetMeanWeight(0, 0, 1, 1.0f);
	Agent->GetCriticNetwork()->SetMeanBias(0, 0, 0.0f);
	Agent->GetCritic2Network()->SetMeanWeight(0, 0, 0, 0.0f);
	Agent->GetCritic2Network()->SetMeanWeight(0, 0, 1, 0.0f);
	Agent->GetCritic2Network()->SetMeanBias(0, 0, 0.0f);

	const TArray<float> State = { 1.0f };
	for (int32 Index = 0; Index < 4; ++Index)
	{
		Agent->StoreTransition(State, { 0.0f }, 0.0f, State, true);
	}
	const float Before = Agent->GetActorNetwork()->Predict(State)[0];
	TestTrue(TEXT("First critic-only step succeeds"), Agent->TrainAgent());
	const float AfterFirst = Agent->GetActorNetwork()->Predict(State)[0];
	TestEqual(TEXT("Actor is unchanged before PolicyDelay"), AfterFirst, Before, 0.0f);
	TestTrue(TEXT("Second step succeeds"), Agent->TrainAgent());
	const float AfterSecond = Agent->GetActorNetwork()->Predict(State)[0];
	TestTrue(TEXT("Actor updates exactly on the delayed step"), AfterSecond > AfterFirst + 0.01f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLTD3SaveLoadTest,
	"DeepRL.TD3.SaveLoadRoundtrip",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLTD3SaveLoadTest::RunTest(const FString& Parameters)
{
	FMath::RandInit(3103);
	UTD3Agent* Source = NewObject<UTD3Agent>(GetTransientPackage());
	Source->InitializeTD3Agent(
		{ 1, 8, 1 }, { 2, 8, 1 },
		{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Tanh },
		{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
		{ -1.0f }, { 1.0f }, ENNOptimizer::Adam,
		0.002f, 0.005f, 0.95f, 0.01f, 8, 64, 8, 0.1f,
		0.15f, 0.25f, 3);
	const TArray<float> State = { 1.0f };
	for (int32 Index = 0; Index < 32; ++Index)
	{
		const float Action = -1.0f + 2.0f * static_cast<float>(Index) / 31.0f;
		Source->StoreTransition(State, { Action }, -FMath::Square(Action - 0.2f), State, true);
	}
	for (int32 Step = 0; Step < 12; ++Step)
	{
		if (!TestTrue(TEXT("Source TD3 trains before save"), Source->TrainAgent()))
		{
			return false;
		}
	}
	const TArray<float> ActorPrediction = Source->GetActorNetwork()->Predict(State);
	const TArray<float> CriticInput = { State[0], ActorPrediction[0] };
	const float Q1Prediction = Source->GetCriticNetwork()->Predict(CriticInput)[0];
	const float Q2Prediction = Source->GetCritic2Network()->Predict(CriticInput)[0];

	const FString RelativePath = TEXT("Tests/TD3_Roundtrip.agent");
	if (!TestTrue(TEXT("TD3 SaveAgent succeeds"), Source->SaveAgent(RelativePath)))
	{
		return false;
	}
	UTD3Agent* Loaded = NewObject<UTD3Agent>(GetTransientPackage());
	const bool bLoaded = Loaded->LoadAgent(RelativePath);
	const FString BasePath = FPaths::ConvertRelativePathToFull(
		FPaths::ProjectSavedDir() / TEXT("Models") / RelativePath);
	for (const TCHAR* Suffix : { TEXT(".actor"), TEXT(".critic"), TEXT(".critic2"), TEXT(".ddpg"), TEXT(".td3") })
	{
		IFileManager::Get().Delete(*(BasePath + Suffix), false, true, true);
	}
	if (!TestTrue(TEXT("TD3 LoadAgent succeeds without prior initialization"), bLoaded))
	{
		return false;
	}
	TestEqual(TEXT("TD3 actor prediction roundtrips"), Loaded->GetActorNetwork()->Predict(State)[0], ActorPrediction[0], 0.0f);
	TestEqual(TEXT("TD3 critic 1 prediction roundtrips"), Loaded->GetCriticNetwork()->Predict(CriticInput)[0], Q1Prediction, 0.0f);
	TestEqual(TEXT("TD3 critic 2 prediction roundtrips"), Loaded->GetCritic2Network()->Predict(CriticInput)[0], Q2Prediction, 0.0f);
	TestEqual(TEXT("Policy delay is restored"), Loaded->PolicyDelay, 3);
	TestEqual(TEXT("Replay memory is restored"), Loaded->GetReplayBufferSize(), Source->GetReplayBufferSize());
	TestTrue(TEXT("Loaded TD3 remains trainable"), Loaded->TrainAgent());
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLTD3EndToEndTest,
	"DeepRL.TD3.ContinuousBanditConvergence",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLTD3EndToEndTest::RunTest(const FString& Parameters)
{
	FMath::RandInit(3104);
	UTD3Agent* Agent = NewObject<UTD3Agent>(GetTransientPackage());
	Agent->InitializeTD3Agent(
		{ 1, 16, 16, 1 }, { 2, 32, 32, 1 },
		{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Leaky_relu, ENNActivationFunction::Tanh },
		{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
		{ -1.0f }, { 1.0f }, ENNOptimizer::Adam,
		0.001f, 0.005f, 0.99f, 0.01f, 64, 1024, 64, 0.0f,
		0.1f, 0.2f, 2);
	const TArray<float> State = { 1.0f };
	const float OptimalAction = -0.3f;
	for (int32 Index = 0; Index < 512; ++Index)
	{
		const float Action = -1.0f + 2.0f * static_cast<float>(Index % 256) / 255.0f;
		Agent->StoreTransition(State, { Action }, -FMath::Square(Action - OptimalAction), State, true);
	}
	for (int32 Step = 0; Step < 4000; ++Step)
	{
		if (!Agent->TrainAgent())
		{
			AddError(TEXT("TD3 TrainAgent unexpectedly failed during convergence test."));
			return false;
		}
	}
	Agent->SetEvaluationMode(true);
	const TArray<float> LearnedAction = Agent->SelectAction(State, true);
	if (!TestEqual(TEXT("TD3 policy emits one action"), LearnedAction.Num(), 1))
	{
		return false;
	}
	TestEqual(TEXT("TD3 actor converges near the continuous optimum"), LearnedAction[0], OptimalAction, 0.12f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLSACSquashedGaussianTest,
	"DeepRL.SAC.SquashedGaussian",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLSACSquashedGaussianTest::RunTest(const FString& Parameters)
{
	const TArray<float> Mu = { 0.2f, -0.4f };
	const TArray<float> RawLogStd = { -0.7f, 0.3f };
	const TArray<float> Epsilon = { 0.5f, -1.2f };
	FSACPolicySample First;
	FSACPolicySample Second;
	if (!TestTrue(TEXT("Controlled squashed sample succeeds"), USACAgent::BuildSquashedGaussianSample(
		Mu, RawLogStd, Epsilon, -20.0f, 2.0f, 1.e-6f, First))
		|| !TestTrue(TEXT("Repeated controlled sample succeeds"), USACAgent::BuildSquashedGaussianSample(
			Mu, RawLogStd, Epsilon, -20.0f, 2.0f, 1.e-6f, Second)))
	{
		return false;
	}
	if (!TestEqual(TEXT("Sample has one action per dimension"), First.Action.Num(), 2))
	{
		return false;
	}
	for (int32 Index = 0; Index < First.Action.Num(); ++Index)
	{
		TestTrue(TEXT("Squashed action remains in [-1, 1]"), First.Action[Index] >= -1.0f && First.Action[Index] <= 1.0f);
		TestEqual(TEXT("Explicit epsilon makes actions reproducible"), First.Action[Index], Second.Action[Index], 0.0f);
	}
	TestTrue(TEXT("Corrected log-probability is finite"), FMath::IsFinite(First.LogProbability));
	TestEqual(TEXT("Explicit epsilon makes log-probability reproducible"),
		First.LogProbability, Second.LogProbability, 0.0f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLSACTanhCorrectionTest,
	"DeepRL.SAC.TanhLogProbabilityCorrection",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLSACTanhCorrectionTest::RunTest(const FString& Parameters)
{
	float LogProbability = 0.0f;
	if (!TestTrue(TEXT("Analytic log-probability case succeeds"), USACAgent::ComputeSquashedLogProbability(
		{ 0.0f }, { 0.0f }, { 0.0f }, 1.e-6f, LogProbability)))
	{
		return false;
	}
	const float Expected = -0.5f * FMath::Loge(2.0f * PI) - FMath::Loge(1.0f + 1.e-6f);
	TestEqual(TEXT("Gaussian density and stabilized tanh correction match the analytic value"),
		LogProbability, Expected, 1.e-6f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLSACCriticTargetTest,
	"DeepRL.SAC.EntropyRegularizedTwinCriticTarget",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLSACCriticTargetTest::RunTest(const FString& Parameters)
{
	float Target = 0.0f;
	if (!TestTrue(TEXT("Non-terminal SAC target succeeds"), USACAgent::ComputeCriticTarget(
		1.0f, false, 0.9f, 4.0f, 2.0f, 0.2f, -0.5f, Target)))
	{
		return false;
	}
	TestEqual(TEXT("Target uses min twin Q and subtracts alpha log-pi"), Target, 2.89f, 1.e-6f);
	if (!TestTrue(TEXT("Terminal SAC target succeeds"), USACAgent::ComputeCriticTarget(
		1.0f, true, 0.9f, 4.0f, 2.0f, 0.2f, -0.5f, Target)))
	{
		return false;
	}
	TestEqual(TEXT("Terminal mask removes critic and entropy bootstrap"), Target, 1.0f, 0.0f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLSACTwinCriticRegressionTest,
	"DeepRL.SAC.TwinCriticRegression",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLSACTwinCriticRegressionTest::RunTest(const FString& Parameters)
{
	UNeuralNetwork* Critic1 = DeepRLTestHelpers::MakeNetwork({ 2, 1 }, { ENNActivationFunction::Linear },
		ENNOptimizer::SGD, ENNWeightInit::Uniform, ENNLossType::No_clipping, 1.0f);
	UNeuralNetwork* Critic2 = DeepRLTestHelpers::MakeNetwork({ 2, 1 }, { ENNActivationFunction::Linear },
		ENNOptimizer::SGD, ENNWeightInit::Uniform, ENNLossType::No_clipping, 1.0f);
	for (UNeuralNetwork* Critic : { Critic1, Critic2 })
	{
		Critic->SetMeanWeight(0, 0, 0, 0.0f);
		Critic->SetMeanWeight(0, 0, 1, 0.0f);
		Critic->SetMeanBias(0, 0, 0.0f);
	}
	const TArray<TArray<float>> Inputs = { { 0.25f, -0.5f }, { 0.25f, -0.5f },
		{ 0.25f, -0.5f }, { 0.25f, -0.5f } };
	const TArray<TArray<float>> Targets = { { 1.5f }, { 1.5f }, { 1.5f }, { 1.5f } };
	for (int32 Step = 0; Step < 120; ++Step)
	{
		Critic1->TrainRegressionBatch(Inputs, Targets, TArray<float>(), 0.05f);
		Critic2->TrainRegressionBatch(Inputs, Targets, TArray<float>(), 0.05f);
	}
	TestEqual(TEXT("Critic 1 converges to the common scalar target"), Critic1->Predict(Inputs[0])[0], 1.5f, 0.01f);
	TestEqual(TEXT("Critic 2 converges to the common scalar target"), Critic2->Predict(Inputs[0])[0], 1.5f, 0.01f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLSACActorAscentTest,
	"DeepRL.SAC.ActorObjectiveAscentSign",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLSACActorAscentTest::RunTest(const FString& Parameters)
{
	UNeuralNetwork* Actor = DeepRLTestHelpers::MakeNetwork({ 1, 2 }, { ENNActivationFunction::Linear },
		ENNOptimizer::SGD, ENNWeightInit::Uniform, ENNLossType::No_clipping, 1.0f);
	UNeuralNetwork* Critic1 = DeepRLTestHelpers::MakeNetwork({ 2, 1 }, { ENNActivationFunction::Linear },
		ENNOptimizer::SGD, ENNWeightInit::Uniform, ENNLossType::No_clipping, 1.0f);
	UNeuralNetwork* Critic2 = DeepRLTestHelpers::MakeNetwork({ 2, 1 }, { ENNActivationFunction::Linear },
		ENNOptimizer::SGD, ENNWeightInit::Uniform, ENNLossType::No_clipping, 1.0f);
	Actor->SetMeanWeight(0, 0, 0, 0.0f);
	Actor->SetMeanBias(0, 0, 0.0f);
	Actor->SetMeanWeight(0, 1, 0, 0.0f);
	Actor->SetMeanBias(0, 1, -1.0f);
	for (UNeuralNetwork* Critic : { Critic1, Critic2 })
	{
		Critic->SetMeanWeight(0, 0, 0, 0.0f);
		Critic->SetMeanWeight(0, 0, 1, 1.0f);
		Critic->SetMeanBias(0, 0, 0.0f);
	}

	const TArray<float> State = { 1.0f };
	const TArray<float> FixedEpsilon = { 0.0f };
	const float Alpha = 0.05f;
	auto EvaluateObjective = [&]()
	{
		const TArray<float> Output = Actor->Predict(State);
		FSACPolicySample Sample;
		USACAgent::BuildSquashedGaussianSample({ Output[0] }, { Output[1] }, FixedEpsilon,
			-2.0f, 2.0f, 1.e-6f, Sample);
		const TArray<float> Input = { State[0], Sample.Action[0] };
		return FMath::Min(Critic1->Predict(Input)[0], Critic2->Predict(Input)[0])
			- Alpha * Sample.LogProbability;
	};
	const float Before = EvaluateObjective();
	for (int32 Step = 0; Step < 40; ++Step)
	{
		const TArray<float> Output = Actor->Predict(State);
		const TArray<float> RawLogStd = { Output[1] };
		FSACPolicySample Sample;
		if (!USACAgent::BuildSquashedGaussianSample({ Output[0] }, RawLogStd, FixedEpsilon,
			-2.0f, 2.0f, 1.e-6f, Sample))
		{
			return false;
		}
		const TArray<float> CriticInput = { State[0], Sample.Action[0] };
		const TArray<float> InputGradient = Critic1->ComputeInputGradient(CriticInput, { 1.0f });
		TArray<float> ActorGradient;
		if (!USACAgent::ComputeActorOutputGradient(Sample.Action, Sample.StandardDeviation,
			FixedEpsilon, RawLogStd, { InputGradient[1] }, Alpha, -2.0f, 2.0f, 1.e-6f, ActorGradient))
		{
			return false;
		}
		Actor->TrainWithOutputGradientBatch({ State }, { ActorGradient }, 0.01f);
	}
	const float After = EvaluateObjective();
	TestTrue(TEXT("Positive actor gradient increases min-Q minus alpha log-pi"), After > Before + 0.1f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLSACLogStdGradientTest,
	"DeepRL.SAC.LogStdEntropyGradientAndClamp",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLSACLogStdGradientTest::RunTest(const FString& Parameters)
{
	const TArray<float> Mu = { 0.1f };
	const TArray<float> Epsilon = { 0.4f };
	const TArray<float> RawLogStd = { -0.3f };
	const float Alpha = 0.2f;
	FSACPolicySample Center;
	if (!USACAgent::BuildSquashedGaussianSample(Mu, RawLogStd, Epsilon, -2.0f, 2.0f, 1.e-6f, Center))
	{
		return false;
	}
	TArray<float> Gradient;
	if (!TestTrue(TEXT("Analytic log-std gradient succeeds"), USACAgent::ComputeActorOutputGradient(
		Center.Action, Center.StandardDeviation, Epsilon, RawLogStd, { 0.0f }, Alpha,
		-2.0f, 2.0f, 1.e-6f, Gradient)))
	{
		return false;
	}
	const float H = 1.e-3f;
	FSACPolicySample Plus;
	FSACPolicySample Minus;
	USACAgent::BuildSquashedGaussianSample(Mu, { RawLogStd[0] + H }, Epsilon, -2.0f, 2.0f, 1.e-6f, Plus);
	USACAgent::BuildSquashedGaussianSample(Mu, { RawLogStd[0] - H }, Epsilon, -2.0f, 2.0f, 1.e-6f, Minus);
	const float NumericalGradient = (-Alpha * Plus.LogProbability + Alpha * Minus.LogProbability) / (2.0f * H);
	TestEqual(TEXT("Entropy component of dJ/dLogStd matches central differences"),
		Gradient[1], NumericalGradient, 2.e-3f);

	TArray<float> SaturatedGradient;
	TestTrue(TEXT("Saturated raw log-std gradient succeeds"), USACAgent::ComputeActorOutputGradient(
		Center.Action, Center.StandardDeviation, Epsilon, { 3.0f }, { 0.0f }, Alpha,
		-2.0f, 2.0f, 1.e-6f, SaturatedGradient));
	TestEqual(TEXT("Clamp derivative cancels saturated raw log-std gradient"), SaturatedGradient[1], 0.0f, 0.0f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLSACTemperatureTest,
	"DeepRL.SAC.AutomaticTemperatureDirections",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLSACTemperatureTest::RunTest(const FString& Parameters)
{
	float LowEntropyLogAlpha = FMath::Loge(0.2f);
	float LowEntropyM = 0.0f;
	float LowEntropyV = 0.0f;
	int32 LowEntropyStep = 0;
	const float BeforeLowEntropy = FMath::Exp(LowEntropyLogAlpha);
	TestTrue(TEXT("Temperature step below target entropy succeeds"), USACAgent::ApplyTemperatureAdamStep(
		/*MeanLogProbability: entropy=-2 below target=-1*/ 2.0f, -1.0f, 0.01f,
		LowEntropyLogAlpha, LowEntropyM, LowEntropyV, LowEntropyStep));
	TestTrue(TEXT("Alpha increases when entropy is below target"), FMath::Exp(LowEntropyLogAlpha) > BeforeLowEntropy);

	float HighEntropyLogAlpha = FMath::Loge(0.2f);
	float HighEntropyM = 0.0f;
	float HighEntropyV = 0.0f;
	int32 HighEntropyStep = 0;
	const float BeforeHighEntropy = FMath::Exp(HighEntropyLogAlpha);
	TestTrue(TEXT("Temperature step above target entropy succeeds"), USACAgent::ApplyTemperatureAdamStep(
		/*MeanLogProbability: entropy=0 above target=-1*/ 0.0f, -1.0f, 0.01f,
		HighEntropyLogAlpha, HighEntropyM, HighEntropyV, HighEntropyStep));
	TestTrue(TEXT("Alpha decreases when entropy is above target"), FMath::Exp(HighEntropyLogAlpha) < BeforeHighEntropy);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLSACActionTest,
	"DeepRL.SAC.ActionsModesBoundsAndNormalization",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLSACActionTest::RunTest(const FString& Parameters)
{
	FMath::RandInit(4201);
	USACAgent* Agent = NewObject<USACAgent>(GetTransientPackage());
	Agent->InitializeAgent(
		{ 2, 8, 4 }, { 4, 8, 1 },
		{ ENNActivationFunction::ReLU, ENNActivationFunction::Linear },
		{ ENNActivationFunction::ReLU, ENNActivationFunction::Linear },
		{ -2.0f, 10.0f }, { 3.0f, 20.0f }, ENNOptimizer::Adam,
		0.001f, 0.001f, 0.001f, 0.99f, 0.005f, 4, 32, 4,
		0.2f, false, true, -1.0f, -20.0f, 2.0f);
	if (!TestTrue(TEXT("SAC action agent initializes"), Agent->IsInitialized()))
	{
		return false;
	}
	const TArray<float> State = { 0.25f, -0.5f };
	const TArray<float> DeterministicA = Agent->SelectAction(State, true);
	const TArray<float> DeterministicB = Agent->SelectAction(State, true);
	if (!TestEqual(TEXT("SAC action has ActionDim components"), DeterministicA.Num(), 2))
	{
		return false;
	}
	TestEqual(TEXT("Deterministic action 0 is reproducible"), DeterministicA[0], DeterministicB[0], 0.0f);
	TestEqual(TEXT("Deterministic action 1 is reproducible"), DeterministicA[1], DeterministicB[1], 0.0f);
	bool bStochasticActionVaries = false;
	for (int32 Draw = 0; Draw < 8; ++Draw)
	{
		const TArray<float> Stochastic = Agent->SelectAction(State, false);
		if (Stochastic.Num() != 2)
		{
			return false;
		}
		TestTrue(TEXT("Stochastic action 0 respects physical bounds"), Stochastic[0] >= -2.0f && Stochastic[0] <= 3.0f);
		TestTrue(TEXT("Stochastic action 1 respects physical bounds"), Stochastic[1] >= 10.0f && Stochastic[1] <= 20.0f);
		bStochasticActionVaries = bStochasticActionVaries
			|| FMath::Abs(Stochastic[0] - DeterministicA[0]) > 1.e-5f
			|| FMath::Abs(Stochastic[1] - DeterministicA[1]) > 1.e-5f;
	}
	TestTrue(TEXT("Training mode samples the Gaussian policy"), bStochasticActionVaries);

	const TArray<float> PhysicalAction = { -1.0f, 17.5f };
	const TArray<float> Normalized = Agent->NormalizeActionForNetwork(PhysicalAction);
	const TArray<float> Roundtrip = Agent->ScaleActionToEnvironment(Normalized);
	TestEqual(TEXT("SAC scale/normalize roundtrip action 0"), Roundtrip[0], PhysicalAction[0], 1.e-6f);
	TestEqual(TEXT("SAC scale/normalize roundtrip action 1"), Roundtrip[1], PhysicalAction[1], 1.e-6f);
	Agent->StoreTransition(State, PhysicalAction, 1.0f, State, false);
	TArray<float> StoredAction;
	TestTrue(TEXT("The stored SAC step can be read back"), Agent->GetExperienceStore().CopyAction(0, StoredAction) && StoredAction.Num() == 2);
	TestEqual(TEXT("SAC replay stores normalized action 0"), StoredAction[0], Normalized[0], 1.e-6f);
	TestEqual(TEXT("SAC replay stores normalized action 1"), StoredAction[1], Normalized[1], 1.e-6f);

	Agent->SetEvaluationMode(true);
	const TArray<float> EvaluationAction = Agent->SelectAction(State, false);
	TestEqual(TEXT("Evaluation mode uses tanh(mu) for action 0"), EvaluationAction[0], DeterministicA[0], 0.0f);
	TestEqual(TEXT("Evaluation mode uses tanh(mu) for action 1"), EvaluationAction[1], DeterministicA[1], 0.0f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLSACSaveLoadTest,
	"DeepRL.SAC.SaveLoadRoundtrip",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLSACSaveLoadTest::RunTest(const FString& Parameters)
{
	FMath::RandInit(4202);
	USACAgent* Source = NewObject<USACAgent>(GetTransientPackage());
	Source->InitializeAgent(
		{ 1, 8, 2 }, { 2, 8, 1 },
		{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
		{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
		{ -1.0f }, { 1.0f }, ENNOptimizer::Adam,
		0.002f, 0.005f, 0.001f, 0.95f, 0.01f, 8, 64, 8,
		0.2f, true, true, -1.0f, -5.0f, 1.0f);
	const TArray<float> State = { 1.0f };
	for (int32 Index = 0; Index < 32; ++Index)
	{
		const float Action = -1.0f + 2.0f * static_cast<float>(Index) / 31.0f;
		Source->StoreTransition(State, { Action }, -FMath::Square(Action - 0.2f), State, true);
	}
	for (int32 Step = 0; Step < 16; ++Step)
	{
		if (!TestTrue(TEXT("Source SAC trains before save"), Source->TrainAgent()))
		{
			return false;
		}
	}
	const TArray<float> ActorPrediction = Source->GetActorNetwork()->Predict(State);
	const TArray<float> CriticInput = { State[0], 0.15f };
	const float Q1Prediction = Source->GetCritic1Network()->Predict(CriticInput)[0];
	const float Q2Prediction = Source->GetCritic2Network()->Predict(CriticInput)[0];
	const float Alpha = Source->GetAlpha();
	Source->SetEvaluationMode(true);

	const FString RelativePath = TEXT("Tests/SAC_Roundtrip.agent");
	if (!TestTrue(TEXT("SAC SaveAgent succeeds"), Source->SaveAgent(RelativePath)))
	{
		return false;
	}
	USACAgent* Loaded = NewObject<USACAgent>(GetTransientPackage());
	const bool bLoaded = Loaded->LoadAgent(RelativePath);
	const FString BasePath = FPaths::ConvertRelativePathToFull(
		FPaths::ProjectSavedDir() / TEXT("Models") / RelativePath);
	for (const TCHAR* Suffix : { TEXT(".sac.actor"), TEXT(".sac.critic1"), TEXT(".sac.critic2"), TEXT(".sac") })
	{
		IFileManager::Get().Delete(*(BasePath + Suffix), false, true, true);
	}
	if (!TestTrue(TEXT("SAC LoadAgent succeeds without prior initialization"), bLoaded))
	{
		return false;
	}
	const TArray<float> LoadedActorPrediction = Loaded->GetActorNetwork()->Predict(State);
	TestEqual(TEXT("SAC actor mu roundtrips"), LoadedActorPrediction[0], ActorPrediction[0], 0.0f);
	TestEqual(TEXT("SAC actor raw log-std roundtrips"), LoadedActorPrediction[1], ActorPrediction[1], 0.0f);
	TestEqual(TEXT("SAC critic 1 roundtrips"), Loaded->GetCritic1Network()->Predict(CriticInput)[0], Q1Prediction, 0.0f);
	TestEqual(TEXT("SAC critic 2 roundtrips"), Loaded->GetCritic2Network()->Predict(CriticInput)[0], Q2Prediction, 0.0f);
	TestEqual(TEXT("SAC alpha roundtrips"), Loaded->GetAlpha(), Alpha, 0.0f);
	TestEqual(TEXT("SAC replay size roundtrips"), Loaded->GetReplayBufferSize(), Source->GetReplayBufferSize());
	TArray<float> LoadedAction, SourceAction;
	TestTrue(TEXT("Both SAC replays can be read at step 5"),
		Loaded->GetExperienceStore().CopyAction(5, LoadedAction) && Source->GetExperienceStore().CopyAction(5, SourceAction));
	TestEqual(TEXT("SAC replay action roundtrips"), LoadedAction.Num() > 0 ? LoadedAction[0] : 1.e9f,
		SourceAction.Num() > 0 ? SourceAction[0] : -1.e9f, 0.0f);
	TestTrue(TEXT("SAC evaluation mode roundtrips"), Loaded->bEvaluationMode);
	TestTrue(TEXT("Loaded SAC remains trainable with restored optimizer states"), Loaded->TrainAgent());
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLSACEndToEndTest,
	"DeepRL.SAC.ContinuousBanditConvergence",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLSACEndToEndTest::RunTest(const FString& Parameters)
{
	FMath::RandInit(4203);
	USACAgent* Agent = NewObject<USACAgent>(GetTransientPackage());
	Agent->InitializeAgent(
		{ 1, 16, 16, 2 }, { 2, 32, 32, 1 },
		{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
		{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
		{ -1.0f }, { 1.0f }, ENNOptimizer::Adam,
		0.001f, 0.005f, 0.001f, 0.99f, 0.01f, 64, 1024, 64,
		0.01f, false, true, -1.0f, -5.0f, 1.0f);
	if (!TestTrue(TEXT("SAC bandit agent initializes"), Agent->IsInitialized()))
	{
		return false;
	}
	const TArray<float> State = { 1.0f };
	const float OptimalAction = 0.35f;
	for (int32 Index = 0; Index < 512; ++Index)
	{
		const float Action = -1.0f + 2.0f * static_cast<float>(Index % 256) / 255.0f;
		Agent->StoreTransition(State, { Action }, -FMath::Square(Action - OptimalAction), State, true);
	}
	for (int32 Step = 0; Step < 3500; ++Step)
	{
		if (!Agent->TrainAgent())
		{
			AddError(TEXT("SAC TrainAgent unexpectedly failed during convergence test."));
			return false;
		}
	}
	Agent->SetEvaluationMode(true);
	const TArray<float> LearnedAction = Agent->SelectAction(State, false);
	if (!TestEqual(TEXT("SAC deterministic mean emits one action"), LearnedAction.Num(), 1))
	{
		return false;
	}
	TestEqual(TEXT("SAC tanh(mu) converges near the continuous optimum"), LearnedAction[0], OptimalAction, 0.15f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLTrainEveryNStepsTest,
	"DeepRL.Agent.TrainEveryNStepsCountsEnvironmentSteps",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLTrainEveryNStepsTest::RunTest(const FString& Parameters)
{
	UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
	Agent->InitializeAgent({ 1, 2 }, { ENNActivationFunction::Linear }, ENNOptimizer::SGD,
		0.01f, 0.9f, 1.0f, 0.1f, 0.99f, 1, 8, 10, 1,
		ENNWeightInit::Uniform, ENNLossType::No_clipping, 1.0f, 0.005f, false, -1.0f, 1.0f);
	Agent->TrainEveryNSteps = 3;

	TestFalse(TEXT("First warm-up environment step does not train"), Agent->TrainAgent());
	TestFalse(TEXT("Second warm-up environment step does not train"), Agent->TrainAgent());
	TestEqual(TEXT("Warm-up calls advance the environment-step counter"), Agent->StepsSinceLastTrain, 2);

	Agent->StoreTransition({ 0.0f }, 0, 1.0f, { 1.0f }, true);
	TestTrue(TEXT("The third environment step trains as soon as replay becomes ready"), Agent->TrainAgent());
	TestEqual(TEXT("Successful interval resets the environment-step counter"), Agent->StepsSinceLastTrain, 0);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLPredictMatchesFeedForwardTest,
	"DeepRL.NeuralNetwork.PredictMatchesFeedForward",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLPredictMatchesFeedForwardTest::RunTest(const FString& Parameters)
{
	const TArray<float> Input = { 0.25f, -0.75f };
	const auto TestExactParity = [this, &Input](UNeuralNetwork* Network, const TCHAR* Label)
	{
		const TArray<float> FeedForwardOutput = Network->FeedForward(Input);
		const TArray<float> PredictOutput = Network->Predict(Input);
		TestEqual(FString::Printf(TEXT("%s output count matches"), Label),
			PredictOutput.Num(), FeedForwardOutput.Num());
		TestTrue(FString::Printf(TEXT("%s output values are bit-exact"), Label),
			PredictOutput == FeedForwardOutput);
	};

	UNeuralNetwork* Simple = NewObject<UNeuralNetwork>(GetTransientPackage());
	Simple->SetRandomSeed(1201);
	Simple->CreateNeuralNetwork(3, { 2, 4, 3 },
		{ ENNActivationFunction::ReLU, ENNActivationFunction::Linear },
		ENNOptimizer::Adam, ENNWeightInit::Xavier, ENNLossType::Huber_loss, 1.0f);
	TestExactParity(Simple, TEXT("Simple head"));

	UNeuralNetwork* Dueling = NewObject<UNeuralNetwork>(GetTransientPackage());
	Dueling->SetRandomSeed(1202);
	Dueling->CreateNeuralNetworkEx(3, { 2, 4, 3 },
		{ ENNActivationFunction::ReLU, ENNActivationFunction::Linear },
		ENNOptimizer::Adam, ENNWeightInit::Xavier, ENNLossType::Huber_loss, 1.0f, true);
	TestExactParity(Dueling, TEXT("Dueling head"));

	UNeuralNetwork* Distributional = NewObject<UNeuralNetwork>(GetTransientPackage());
	Distributional->SetRandomSeed(1203);
	Distributional->CreateNeuralNetworkEx(3, { 2, 4, 2 },
		{ ENNActivationFunction::ReLU, ENNActivationFunction::Linear },
		ENNOptimizer::Adam, ENNWeightInit::Xavier, ENNLossType::Huber_loss, 1.0f,
		false, false, 0.5f, true, 5, -2.0f, 2.0f);
	TestExactParity(Distributional, TEXT("Distributional head"));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLReplayResizeOnLoadTest,
	"DeepRL.ReplayBuffer.ResizeOnLoadIsExplicit",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLReplayResizeOnLoadTest::RunTest(const FString& Parameters)
{
	UReplayBuffer* SavedBuffer = NewObject<UReplayBuffer>(GetTransientPackage());
	SavedBuffer->InitializeBuffer(5);
	for (int32 Action = 0; Action < 7; ++Action)
	{
		SavedBuffer->AddTransition({ static_cast<float>(Action) }, Action, static_cast<float>(Action),
			{ static_cast<float>(Action + 1) }, false);
	}

	FBufferArchive SavedArchive;
	if (!TestTrue(TEXT("Replay fixture serializes"), SavedBuffer->SaveToArchive(SavedArchive)))
	{
		return false;
	}

	UReplayBuffer* LoadedBuffer = NewObject<UReplayBuffer>(GetTransientPackage());
	LoadedBuffer->InitializeBuffer(3);
	FMemoryReader Reader(SavedArchive, true);
	if (!TestTrue(TEXT("Replay loads into a different configured capacity"),
		LoadedBuffer->LoadFromArchive(Reader)))
	{
		return false;
	}
	TestEqual(TEXT("Configured replay capacity is retained"), LoadedBuffer->GetMaxSize(), 3);
	TestEqual(TEXT("Replay is truncated to the configured capacity"), LoadedBuffer->GetCurrentSize(), 3);

	const auto RetainedActions = [](UReplayBuffer* Buffer)
	{
		TArray<int32> Actions;
		for (int32 Logical = 0; Logical < Buffer->GetCurrentSize(); ++Logical)
		{
			TArray<float> Action;
			Buffer->GetStore().CopyAction(Logical, Action);
			Actions.Add(Action.Num() > 0 ? static_cast<int32>(Action[0]) : -1);
		}
		return Actions;
	};
	TestTrue(TEXT("Only the three most recent transitions are retained, oldest first"),
		RetainedActions(LoadedBuffer) == TArray<int32>({ 4, 5, 6 }));

	LoadedBuffer->AddTransition({ 7.0f }, 7, 7.0f, { 8.0f }, false);
	TestTrue(TEXT("New insertion replaces the oldest retained transition"),
		RetainedActions(LoadedBuffer) == TArray<int32>({ 5, 6, 7 }));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLParameterCountOverflowTest,
	"DeepRL.NeuralNetwork.RejectsParameterCountOverflow",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLParameterCountOverflowTest::RunTest(const FString& Parameters)
{
	AddExpectedError(TEXT("InitializeNetwork: Parameter count exceeds the int32 limit"),
		EAutomationExpectedErrorFlags::Contains, 1);
	AddExpectedError(TEXT("SaveModel: Cannot save an uninitialized network"),
		EAutomationExpectedErrorFlags::Contains, 1);

	UNeuralNetwork* Network = NewObject<UNeuralNetwork>(GetTransientPackage());
	Network->CreateNeuralNetwork(
		2,
		{ MAX_int32, 2 },
		{ ENNActivationFunction::Linear },
		ENNOptimizer::SGD,
		ENNWeightInit::Uniform,
		ENNLossType::No_clipping,
		1.0f);

	TestFalse(TEXT("An overflowing network remains uninitialized"),
		Network->SaveModel(TEXT("Tests/DeepRL_OverflowMustNotSave.model")));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLAmbiguousEnumLabelsTest,
	"DeepRL.Config.AmbiguousEnumLabelsAreRejected",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLAmbiguousEnumLabelsTest::RunTest(const FString& Parameters)
{
	ENNWeightInit WeightInit = ENNWeightInit::He;
	TestTrue(TEXT("Xavier/Glorot remains an explicit alias"),
		URLConfigFunctionLibrary::ParseWeightInit(TEXT("Xavier/Glorot"), WeightInit));
	TestEqual(TEXT("Xavier/Glorot maps to Xavier"), WeightInit, ENNWeightInit::Xavier);

	TestTrue(TEXT("Uniform [-1/1] remains an explicit alias"),
		URLConfigFunctionLibrary::ParseWeightInit(TEXT("Uniform [-1/1]"), WeightInit));
	TestEqual(TEXT("Uniform [-1/1] maps to Uniform"), WeightInit, ENNWeightInit::Uniform);

	ENNActivationFunction Activation = ENNActivationFunction::Linear;
	TestFalse(TEXT("An arbitrary partial label is rejected"),
		URLConfigFunctionLibrary::ParseActivationFunction(TEXT("Leaky"), Activation));
	return true;
}

// --- Legacy continuous sidecars --------------------------------------------------------------------

namespace DeepRLLegacySidecarHelpers
{
	/** Captures log lines so a test can assert that a warning was really written. */
	class FRLCaptureDevice : public FOutputDevice
	{
	public:
		virtual void Serialize(const TCHAR* Message, ELogVerbosity::Type Verbosity, const FName& Category) override
		{
			Lines.Add(FString::Printf(TEXT("%s: %s"), ToString(Verbosity), Message));
		}
		bool Contains(const TCHAR* Text) const
		{
			return Lines.ContainsByPredicate([Text](const FString& Line) { return Line.Contains(Text); });
		}
		TArray<FString> Lines;
	};

	/**
	 * Turns a version-2 sidecar into a legacy version-1 one: the version field becomes 1, a write index and a
	 * transition count surround the evaluation byte, and garbage stands in for the old per-transition records.
	 * The agents ignore everything after the count.
	 */
	TArray<uint8> MakeLegacyVersionOne(const TArray<uint8>& VersionTwo, int32 ReplayBlobSize, int32 Transitions)
	{
		const int32 EvaluationPosition = VersionTwo.Num() - (static_cast<int32>(sizeof(int32)) + ReplayBlobSize) - 1;
		TArray<uint8> Legacy;
		Legacy.Append(VersionTwo.GetData(), EvaluationPosition);
		const int32 One = 1;
		FMemory::Memcpy(Legacy.GetData() + 4, &One, sizeof(int32));
		Legacy.Append(reinterpret_cast<const uint8*>(&Transitions), sizeof(int32)); // write index (equals the count)
		Legacy.Add(VersionTwo[EvaluationPosition]);
		Legacy.Append(reinterpret_cast<const uint8*>(&Transitions), sizeof(int32));
		for (int32 I = 0; I < 64; ++I)
		{
			Legacy.Add(static_cast<uint8>(I * 13 + 5));
		}
		return Legacy;
	}

	FString ModelFile(const FString& Name)
	{
		return FPaths::ProjectSavedDir() / TEXT("Models") / Name;
	}

	/** One of the three continuous agents behind a uniform surface for the legacy-sidecar test. */
	struct FContinuousAgentHandle
	{
		UDDPGAgent* Ddpg = nullptr; // also TD3
		USACAgent* Sac = nullptr;

		static FContinuousAgentHandle Create(const FString& Kind)
		{
			FContinuousAgentHandle Handle;
			if (Kind == TEXT("SAC"))
			{
				Handle.Sac = NewObject<USACAgent>(GetTransientPackage());
				Handle.Sac->InitializeAgent({ 1, 8, 2 }, { 2, 8, 1 }, { ENNActivationFunction::ReLU, ENNActivationFunction::Linear },
					{ ENNActivationFunction::ReLU, ENNActivationFunction::Linear }, { -1.0f }, { 1.0f }, ENNOptimizer::Adam,
					0.001f, 0.001f, 0.001f, 0.99f, 0.01f, 8, 64, 8, 0.2f, true, true, -1.0f, -20.0f, 2.0f);
			}
			else if (Kind == TEXT("TD3"))
			{
				UTD3Agent* Agent = NewObject<UTD3Agent>(GetTransientPackage());
				Agent->InitializeTD3Agent({ 1, 8, 1 }, { 2, 8, 1 }, { ENNActivationFunction::ReLU, ENNActivationFunction::Tanh },
					{ ENNActivationFunction::ReLU, ENNActivationFunction::Linear }, { -1.0f }, { 1.0f }, ENNOptimizer::Adam,
					0.001f, 0.001f, 0.99f, 0.01f, 8, 64, 8, 0.1f, 0.2f, 0.5f, 2);
				Handle.Ddpg = Agent;
			}
			else
			{
				Handle.Ddpg = NewObject<UDDPGAgent>(GetTransientPackage());
				Handle.Ddpg->InitializeAgent({ 1, 8, 1 }, { 2, 8, 1 }, { ENNActivationFunction::ReLU, ENNActivationFunction::Tanh },
					{ ENNActivationFunction::ReLU, ENNActivationFunction::Linear }, { -1.0f }, { 1.0f }, ENNOptimizer::Adam,
					0.001f, 0.001f, 0.99f, 0.01f, 8, 64, 8, 0.1f);
			}
			return Handle;
		}

		void Store(float Action, bool bDone) const
		{
			const TArray<float> State = { 0.5f };
			if (Sac) { Sac->StoreTransition(State, { Action }, 1.0f, State, bDone); }
			else { Ddpg->StoreTransition(State, { Action }, 1.0f, State, bDone); }
		}
		bool Train() const { return Sac ? Sac->TrainAgent() : Ddpg->TrainAgent(); }
		bool Save(const FString& Prefix) const { return Sac ? Sac->SaveAgent(Prefix) : Ddpg->SaveAgent(Prefix); }
		bool Load(const FString& Prefix) const { return Sac ? Sac->LoadAgent(Prefix) : Ddpg->LoadAgent(Prefix); }
		int32 ReplaySize() const { return Sac ? Sac->GetReplayBufferSize() : Ddpg->GetReplayBufferSize(); }
		const FRLExperienceStore& GetStore() const { return Sac ? Sac->GetExperienceStore() : Ddpg->GetExperienceStore(); }
	};
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLLegacyContinuousSidecarIgnored,
	"DeepRL.Replay.LegacyContinuousSidecarIgnored",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLLegacyContinuousSidecarIgnored::RunTest(const FString& Parameters)
{
	using namespace DeepRLLegacySidecarHelpers;
	const FString Root = TEXT("Tests/LegacyContinuous/") + FGuid::NewGuid().ToString(EGuidFormats::Digits);

	struct FCase { const TCHAR* Name; const TCHAR* Suffix; };
	const FCase Cases[] = { { TEXT("DDPG"), TEXT(".ddpg") }, { TEXT("TD3"), TEXT(".ddpg") }, { TEXT("SAC"), TEXT(".sac") } };
	for (const FCase& Case : Cases)
	{
		const FString Prefix = Root / Case.Name;
		const FContinuousAgentHandle Source = FContinuousAgentHandle::Create(Case.Name);
		FContinuousAgentHandle Loaded = FContinuousAgentHandle::Create(Case.Name);
		for (int32 Step = 0; Step < 40; ++Step)
		{
			Source.Store(-1.0f + 2.0f * float(Step) / 39.0f, true);
		}
		if (!TestTrue(*FString::Printf(TEXT("%s trains before saving"), Case.Name), Source.Train())
			|| !TestTrue(*FString::Printf(TEXT("%s saves"), Case.Name), Source.Save(Prefix)))
		{
			return false;
		}

		// Version 2: the replay comes back in full and training continues.
		if (!TestTrue(*FString::Printf(TEXT("%s loads its own version 2 sidecar"), Case.Name), Loaded.Load(Prefix)))
		{
			return false;
		}
		TestEqual(*FString::Printf(TEXT("%s keeps its whole replay"), Case.Name), Loaded.ReplaySize(), 40);
		TArray<uint8> SourceBytes, LoadedBytes;
		FString Error;
		Source.GetStore().SerializeToBytes(SourceBytes, Error);
		Loaded.GetStore().SerializeToBytes(LoadedBytes, Error);
		TestTrue(*FString::Printf(TEXT("%s replay is bit-identical after the load"), Case.Name), SourceBytes == LoadedBytes);
		TestTrue(*FString::Printf(TEXT("%s keeps training after the load"), Case.Name), Loaded.Train());

		// Version 1: the replay is ignored with a warning, the networks and settings still load.
		TArray<uint8> VersionTwo;
		const FString SidecarPath = ModelFile(Prefix + Case.Suffix);
		if (!TestTrue(*FString::Printf(TEXT("%s sidecar is readable"), Case.Name), FFileHelper::LoadFileToArray(VersionTwo, *SidecarPath)))
		{
			return false;
		}
		const TArray<uint8> Legacy = MakeLegacyVersionOne(VersionTwo, SourceBytes.Num(), 3);
		TestTrue(*FString::Printf(TEXT("%s legacy sidecar is written"), Case.Name), FFileHelper::SaveArrayToFile(Legacy, *SidecarPath));
		Loaded = FContinuousAgentHandle::Create(Case.Name);
		// Not registered as an expected message: the framework would downgrade the warning this test asserts on.
		DeepRLLegacySidecarHelpers::FRLCaptureDevice Capture;
		GLog->AddOutputDevice(&Capture);
		const bool bLegacyLoaded = Loaded.Load(Prefix);
		GLog->FlushThreadedLogs(); // delivery to output devices can be deferred to the log thread
		GLog->RemoveOutputDevice(&Capture);
		TestTrue(*FString::Printf(TEXT("%s loads a legacy sidecar"), Case.Name), bLegacyLoaded);
		TestTrue(*FString::Printf(TEXT("%s writes the legacy-replay warning"), Case.Name), Capture.Contains(TEXT("Warning: ")) && Capture.Contains(TEXT("Legacy replay")));
		TestEqual(*FString::Printf(TEXT("%s starts with an empty replay"), Case.Name), Loaded.ReplaySize(), 0);
		for (int32 Step = 0; Step < 40; ++Step)
		{
			Loaded.Store(-1.0f + 2.0f * float(Step) / 39.0f, true);
		}
		TestTrue(*FString::Printf(TEXT("%s trains on fresh experience after a legacy load"), Case.Name), Loaded.Train());

		// A damaged legacy header and a damaged version-2 container are refused, like any invalid sidecar.
		TArray<uint8> Damaged = Legacy;
		Damaged[0] ^= 1;
		FFileHelper::SaveArrayToFile(Damaged, *SidecarPath);
		// Narrow patterns with exact counts: a broad one would also swallow the legacy-replay warning asserted above.
		if (FCString::Strcmp(Case.Name, TEXT("SAC")) == 0)
		{
			AddExpectedError(TEXT("SAC LoadAgent: Training state is invalid"), EAutomationExpectedErrorFlags::Contains, 2);
		}
		else
		{
			AddExpectedError(TEXT("DDPG LoadAgent: Model or training state is invalid"), EAutomationExpectedErrorFlags::Contains, 2);
		}
		if (FCString::Strcmp(Case.Name, TEXT("TD3")) == 0)
		{
			AddExpectedError(TEXT("TD3 LoadAgent: Base agent or TD3 state is invalid"), EAutomationExpectedErrorFlags::Contains, 2);
		}
		AddExpectedError(TEXT("LoadAgent: The replay container is invalid"), EAutomationExpectedErrorFlags::Contains, 1);
		TestFalse(*FString::Printf(TEXT("%s refuses a legacy sidecar with a damaged header"), Case.Name), Loaded.Load(Prefix));
		TArray<uint8> Flipped = VersionTwo;
		Flipped[Flipped.Num() - 40] ^= 0x10;
		FFileHelper::SaveArrayToFile(Flipped, *SidecarPath);
		TestFalse(*FString::Printf(TEXT("%s refuses a corrupted replay container"), Case.Name), Loaded.Load(Prefix));
	}
	return true;
}

// --- Continuous agents on the store: terminal masking and seeding -----------------------------------

namespace DeepRLContinuousStoreHelpers
{
	float CriticValue(const DeepRLLegacySidecarHelpers::FContinuousAgentHandle& Handle, float State, float Action)
	{
		UNeuralNetwork* Critic = Handle.Sac ? Handle.Sac->GetCritic1Network() : Handle.Ddpg->GetCriticNetwork();
		const TArray<float> Output = Critic->Predict({ State, Action });
		return Output.Num() == 1 ? Output[0] : TNumericLimits<float>::Max();
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLContinuousTerminalMasking,
	"DeepRL.Replay.ContinuousTerminalStepsHaveNoBootstrap",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLContinuousTerminalMasking::RunTest(const FString& Parameters)
{
	using namespace DeepRLLegacySidecarHelpers;
	using namespace DeepRLContinuousStoreHelpers;
	// Every step terminates with reward 1, so the critic must converge to 1. A bootstrap term would keep
	// pushing it above 1 (the targets feed back through gamma = 0.99).
	for (const TCHAR* Kind : { TEXT("DDPG"), TEXT("TD3"), TEXT("SAC") })
	{
		const FContinuousAgentHandle Agent = FContinuousAgentHandle::Create(Kind);
		for (int32 Step = 0; Step < 64; ++Step)
		{
			Agent.Store(-1.0f + 2.0f * float(Step % 16) / 15.0f, true);
		}
		for (int32 Step = 0; Step < 500; ++Step)
		{
			Agent.Train();
		}
		const float Value = CriticValue(Agent, 0.5f, 0.0f);
		TestTrue(*FString::Printf(TEXT("%s critic converges to the terminal reward (got %g)"), Kind, Value), FMath::Abs(Value - 1.0f) < 0.25f);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLContinuousSeededReplay,
	"DeepRL.Replay.ContinuousReplaySamplingIsSeeded",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLContinuousSeededReplay::RunTest(const FString& Parameters)
{
	using namespace DeepRLLegacySidecarHelpers;
	using namespace DeepRLContinuousStoreHelpers;
	// bSeedFirst: seed before initialization (weights reproducible too). Otherwise the agent is initialized from the
	// same global stream and seeded afterwards, with the global stream perturbed in between, so only agent-owned
	// streams (the store's among them) can make two runs agree.
	const auto Run = [](const TCHAR* Kind, int32 Seed, bool bSeedFirst, int32 Perturb)
	{
		FMath::RandInit(bSeedFirst ? Seed * 31 + 7 : 99); // the global stream differs between seeded runs on purpose
		FContinuousAgentHandle Handle;
		if (FCString::Strcmp(Kind, TEXT("SAC")) == 0)
		{
			USACAgent* Agent = NewObject<USACAgent>(GetTransientPackage());
			if (bSeedFirst) { Agent->SetRandomSeed(Seed); }
			Agent->InitializeAgent({ 1, 8, 2 }, { 2, 8, 1 }, { ENNActivationFunction::ReLU, ENNActivationFunction::Linear },
				{ ENNActivationFunction::ReLU, ENNActivationFunction::Linear }, { -1.0f }, { 1.0f }, ENNOptimizer::Adam,
				0.001f, 0.001f, 0.001f, 0.99f, 0.01f, 8, 64, 8, 0.2f, true, true, -1.0f, -20.0f, 2.0f);
			Handle.Sac = Agent;
			if (!bSeedFirst) { for (int32 I = 0; I < Perturb; ++I) { (void)FMath::Rand(); } Agent->SetRandomSeed(Seed); }
		}
		else
		{
			UDDPGAgent* Agent = NewObject<UDDPGAgent>(GetTransientPackage());
			if (bSeedFirst) { Agent->SetRandomSeed(Seed); }
			Agent->InitializeAgent({ 1, 8, 1 }, { 2, 8, 1 }, { ENNActivationFunction::ReLU, ENNActivationFunction::Tanh },
				{ ENNActivationFunction::ReLU, ENNActivationFunction::Linear }, { -1.0f }, { 1.0f }, ENNOptimizer::Adam,
				0.001f, 0.001f, 0.99f, 0.01f, 8, 64, 8, 0.1f);
			Handle.Ddpg = Agent;
			if (!bSeedFirst) { for (int32 I = 0; I < Perturb; ++I) { (void)FMath::Rand(); } Agent->SetRandomSeed(Seed); }
		}
		for (int32 Step = 0; Step < 40; ++Step)
		{
			Handle.Store(-1.0f + 2.0f * float(Step) / 39.0f, Step % 5 == 4);
		}
		for (int32 Step = 0; Step < 30; ++Step)
		{
			Handle.Train();
		}
		return CriticValue(Handle, 0.5f, 0.3f);
	};
	for (const TCHAR* Kind : { TEXT("DDPG"), TEXT("SAC") })
	{
		const float A = Run(Kind, 1234, true, 0);
		const float B = Run(Kind, 1234, true, 0);
		const float C = Run(Kind, 4321, true, 0);
		TestEqual(*FString::Printf(TEXT("%s: the same seed gives the same trained critic"), Kind), A, B, 0.0f);
		TestTrue(*FString::Printf(TEXT("%s: another seed gives another one"), Kind), A != C);
		TestEqual(*FString::Printf(TEXT("%s: seeding after initialization seeds the replay sampling too"), Kind),
			Run(Kind, 777, false, 0), Run(Kind, 777, false, 9), 0.0f);
	}
	return true;
}


// --- DQN on the experience store: facade, legacy sidecars, priorities ---------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLReplayFacadeSurfaceTest,
	"DeepRL.ReplayBuffer.FacadeKeepsBlueprintSurface",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLReplayFacadeSurfaceTest::RunTest(const FString& Parameters)
{
	AddExpectedError(TEXT("InitializeBuffer: Buffer size must be in"), EAutomationExpectedErrorFlags::Contains, 1);
	AddExpectedError(TEXT("AddTransition: Buffer not initialized"), EAutomationExpectedErrorFlags::Contains, 1);

	UReplayBuffer* Buffer = NewObject<UReplayBuffer>(GetTransientPackage());
	Buffer->AddTransition({ 0.f }, 0, 0.f, { 1.f }, false);
	TestEqual(TEXT("A buffer that was never initialized stores nothing"), Buffer->GetCurrentSize(), 0);
	Buffer->InitializeBuffer(0);
	TestEqual(TEXT("A refused size leaves the buffer unconfigured"), Buffer->GetMaxSize(), 0);

	Buffer->InitializeBuffer(6);
	TestEqual(TEXT("Capacity is reported"), Buffer->GetMaxSize(), 6);
	TestFalse(TEXT("An empty buffer is not ready"), Buffer->IsReadyForSampling(1));
	TestFalse(TEXT("A zero batch is never ready"), Buffer->IsReadyForSampling(0));
	// The layout is inferred from the first transition: two values per state.
	for (int32 Step = 0; Step < 4; ++Step)
	{
		Buffer->AddTransition({ float(Step), 0.f }, Step, 1.0f, { float(Step + 1), 0.f }, false);
	}
	TestEqual(TEXT("Four transitions are stored"), Buffer->GetCurrentSize(), 4);
	TestTrue(TEXT("Ready for a batch of four"), Buffer->IsReadyForSampling(4));
	TestFalse(TEXT("Not ready for a batch of five"), Buffer->IsReadyForSampling(5));
	Buffer->AddTransition({ 9.f, 9.f, 9.f }, 0, 1.0f, { 9.f, 9.f, 9.f }, false);
	TestEqual(TEXT("A transition of another size is refused by the inferred layout"), Buffer->GetCurrentSize(), 4);
	for (int32 Step = 4; Step < 12; ++Step)
	{
		Buffer->AddTransition({ float(Step), 0.f }, Step, 1.0f, { float(Step + 1), 0.f }, false);
	}
	TestEqual(TEXT("The ring never exceeds the capacity"), Buffer->GetCurrentSize(), 6);

	// Seeding is reproducible and survives re-initialization.
	const auto Draw = [](int32 Seed)
	{
		UReplayBuffer* Seeded = NewObject<UReplayBuffer>(GetTransientPackage());
		Seeded->SetRandomSeed(Seed);
		Seeded->InitializeBuffer(32);
		for (int32 Step = 0; Step < 20; ++Step)
		{
			Seeded->AddTransition({ float(Step) }, Step % 4, float(Step), { float(Step + 1) }, Step == 19);
		}
		FRLExperienceBatch Batch;
		FString Error;
		Seeded->GetStore().SampleUniform(16, 1, 0.9f, Batch, Error);
		return Batch.RowIds;
	};
	TestTrue(TEXT("The same seed draws the same rows"), Draw(5) == Draw(5));
	TestTrue(TEXT("Another seed draws other rows"), Draw(5) != Draw(6));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLLegacyDqnSidecarTest,
	"DeepRL.Replay.LegacyDqnSidecarIgnored",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLLegacyDqnSidecarTest::RunTest(const FString& Parameters)
{
	using namespace DeepRLLegacySidecarHelpers;
	const FString Prefix = TEXT("Tests/LegacyDqn/") + FGuid::NewGuid().ToString(EGuidFormats::Digits) + TEXT("/Agent");
	const auto MakeAgent = [](bool bRequireReplay)
	{
		UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
		Agent->bRequireReplayOnLoad = bRequireReplay;
		Agent->InitializeAgent({ 1, 8, 2 }, { ENNActivationFunction::ReLU, ENNActivationFunction::Linear }, ENNOptimizer::Adam,
			0.01f, 0.9f, 1.0f, 0.1f, 0.99f, 8, 64, 10, 8);
		return Agent;
	};
	UDeepQLearningAgent* Source = MakeAgent(false);
	for (int32 Step = 0; Step < 40; ++Step)
	{
		Source->StoreTransition({ float(Step % 10) / 10.0f }, Step % 2, 0.5f, { float(Step % 10 + 1) / 10.0f }, Step % 10 == 9);
	}
	for (int32 Step = 0; Step < 10; ++Step)
	{
		Source->TrainAgent();
	}
	Source->SetEpsilon(0.37f);
	if (!TestTrue(TEXT("The agent saves"), Source->SaveAgent(Prefix)))
	{
		return false;
	}

	// Version 3: the replay comes back whole and training continues.
	UDeepQLearningAgent* Loaded = MakeAgent(true);
	if (!TestTrue(TEXT("A version 3 sidecar loads"), Loaded->LoadAgent(Prefix)))
	{
		return false;
	}
	TestEqual(TEXT("The replay memory is restored"), Loaded->GetReplayBufferSize(), 40);
	TestEqual(TEXT("Epsilon is restored"), Loaded->GetEpsilon(), 0.37f, 1.e-6f);
	TArray<uint8> SourceBytes, LoadedBytes;
	FString Error;
	Source->GetReplayBufferPtr()->GetStore().SerializeToBytes(SourceBytes, Error);
	Loaded->GetReplayBufferPtr()->GetStore().SerializeToBytes(LoadedBytes, Error);
	TestTrue(TEXT("The restored replay is identical"), SourceBytes == LoadedBytes);
	TestTrue(TEXT("Training continues after the load"), Loaded->TrainAgent());

	// Versions 1 and 2: crafted from the version 3 file. The replay payload is not read.
	TArray<uint8> VersionThree;
	const FString SidecarPath = ModelFile(Prefix + TEXT(".bin.replay"));
	if (!TestTrue(TEXT("The sidecar is readable"), FFileHelper::LoadFileToArray(VersionThree, *SidecarPath)))
	{
		return false;
	}
	const auto WithVersion = [&VersionThree](int32 Version)
	{
		TArray<uint8> Legacy = VersionThree;
		FMemory::Memcpy(Legacy.GetData() + 4, &Version, sizeof(int32));
		if (Version == 1)
		{
			Legacy.RemoveAt(24, 4); // version 1 has no PER beta after the four header values
		}
		return Legacy;
	};
	for (const int32 Version : { 2, 1 })
	{
		FFileHelper::SaveArrayToFile(WithVersion(Version), *SidecarPath);

		// Without bRequireReplayOnLoad: the model loads, the replay restarts empty, a warning says so.
		UDeepQLearningAgent* Lenient = MakeAgent(false);
		DeepRLLegacySidecarHelpers::FRLCaptureDevice Capture;
		GLog->AddOutputDevice(&Capture);
		const bool bLoaded = Lenient->LoadAgent(Prefix);
		GLog->FlushThreadedLogs();
		GLog->RemoveOutputDevice(&Capture);
		TestTrue(*FString::Printf(TEXT("A version %d sidecar loads leniently"), Version), bLoaded);
		TestEqual(*FString::Printf(TEXT("Version %d: the replay memory restarts empty"), Version), Lenient->GetReplayBufferSize(), 0);
		TestEqual(*FString::Printf(TEXT("Version %d: epsilon still comes from the sidecar"), Version), Lenient->GetEpsilon(), 0.37f, 1.e-6f);
		TestTrue(*FString::Printf(TEXT("Version %d: the warning is written"), Version),
			Capture.Contains(TEXT("Warning: ")) && Capture.Contains(TEXT("Legacy replay")));
		for (int32 Step = 0; Step < 40; ++Step)
		{
			Lenient->StoreTransition({ float(Step % 10) / 10.0f }, Step % 2, 0.5f, { float(Step % 10 + 1) / 10.0f }, Step % 10 == 9);
		}
		TestTrue(*FString::Printf(TEXT("Version %d: training works on fresh experience"), Version), Lenient->TrainAgent());

		// With bRequireReplayOnLoad: refused, like an invalid sidecar.
		AddExpectedError(TEXT("cannot be loaded and bRequireReplayOnLoad is enabled"), EAutomationExpectedErrorFlags::Contains, 1);
		AddExpectedError(TEXT("LoadAgent: Model loaded, but training state is invalid"), EAutomationExpectedErrorFlags::Contains, 1);
		UDeepQLearningAgent* Strict = MakeAgent(true);
		TestFalse(*FString::Printf(TEXT("A version %d sidecar is refused when the replay is required"), Version), Strict->LoadAgent(Prefix));
	}

	// A corrupted version 3 container is refused.
	TArray<uint8> Flipped = VersionThree;
	Flipped[Flipped.Num() - 30] ^= 0x04;
	FFileHelper::SaveArrayToFile(Flipped, *SidecarPath);
	AddExpectedError(TEXT("LoadFromArchive: The replay container is invalid"), EAutomationExpectedErrorFlags::Contains, 1);
	AddExpectedError(TEXT("LoadTrainingState: Invalid training state file"), EAutomationExpectedErrorFlags::Contains, 1);
	AddExpectedError(TEXT("LoadAgent: Model loaded, but training state is invalid"), EAutomationExpectedErrorFlags::Contains, 1);
	TestFalse(TEXT("A corrupted container is refused"), MakeAgent(false)->LoadAgent(Prefix));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLPrioritizedAgentPrioritiesTest,
	"DeepRL.Agent.PrioritizedTrainingUpdatesPriorities",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLPrioritizedAgentPrioritiesTest::RunTest(const FString& Parameters)
{
	UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
	Agent->SetRandomSeed(21);
	Agent->ConfigureRainbow(false, false, false, false, 1, /*PER*/ true, 0.6f, 0.4f, 0.01f);
	Agent->InitializeAgent({ 1, 8, 2 }, { ENNActivationFunction::ReLU, ENNActivationFunction::Linear }, ENNOptimizer::Adam,
		0.01f, 0.9f, 1.0f, 0.1f, 0.99f, 8, 64, 10, 8);
	for (int32 Step = 0; Step < 32; ++Step)
	{
		Agent->StoreTransition({ float(Step % 8) / 8.0f }, Step % 2, float(Step % 3), { float(Step % 8 + 1) / 8.0f }, Step % 8 == 7);
	}
	const FRLExperienceStore& Store = Agent->GetReplayBufferPtr()->GetStore();
	for (int32 Step = 0; Step < 6; ++Step)
	{
		if (!TestTrue(TEXT("Prioritized training runs"), Agent->TrainAgent()))
		{
			return false;
		}
	}
	TestTrue(TEXT("The sum tree exists once prioritized replay is used"), Store.IsPriorityTreeAllocated());
	TSet<float> Distinct;
	for (int32 Slot = 0; Slot < Store.GetCount(); ++Slot)
	{
		Distinct.Add(Store.GetSlotPriority(Slot));
	}
	TestTrue(TEXT("Training wrote TD-error based priorities: the leaves are no longer uniform"), Distinct.Num() > 3);
	TestTrue(TEXT("Beta annealed"), Agent->CurrentPriorityBeta > 0.4f);

	// A plain agent never allocates the tree.
	UDeepQLearningAgent* Plain = NewObject<UDeepQLearningAgent>(GetTransientPackage());
	Plain->InitializeAgent({ 1, 8, 2 }, { ENNActivationFunction::ReLU, ENNActivationFunction::Linear }, ENNOptimizer::Adam,
		0.01f, 0.9f, 1.0f, 0.1f, 0.99f, 8, 64, 10, 8);
	for (int32 Step = 0; Step < 32; ++Step)
	{
		Plain->StoreTransition({ float(Step % 8) / 8.0f }, Step % 2, 1.0f, { float(Step % 8 + 1) / 8.0f }, Step % 8 == 7);
	}
	Plain->TrainAgent();
	TestFalse(TEXT("A non-prioritized agent never allocates the sum tree"), Plain->GetReplayBufferPtr()->GetStore().IsPriorityTreeAllocated());
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
