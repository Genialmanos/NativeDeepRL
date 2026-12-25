// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

// Tests of the policy contract and of the agent adapters (extension contract 2).

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "Contracts/RLPolicy.h"
#include "Policies/RLAgentPolicyAdapters.h"
#include "DDPGAgent.h"
#include "DeepQLearningAgent.h"
#include "PPOAgent.h"
#include "SACAgent.h"
#include "HAL/FileManager.h"
#include "Misc/Paths.h"

#include <limits>

namespace RLPolicyAdapterTestHelpers
{
	const TCHAR* const Folder = TEXT("Tests/PolicyAdapter");

	void DeleteFolder()
	{
		IFileManager::Get().DeleteDirectory(
			*FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() / TEXT("Models") / Folder), false, true);
	}

	bool SameBits(const TArray<float>& A, const TArray<float>& B)
	{
		return A.Num() == B.Num() && (A.Num() == 0 || FMemory::Memcmp(A.GetData(), B.GetData(), A.Num() * sizeof(float)) == 0);
	}

	FRLDecisionRequest MakeRequest(const TArray<float>& Observation)
	{
		FRLDecisionRequest Request;
		Request.Observation = Observation;
		Request.Task = ERLDecisionTask::Action;
		return Request;
	}

	/** Minimal non-learning policy used to test the default asynchronous path. */
	class FRLTestConstantPolicy : public IRLPolicy
	{
	public:
		FRLTestConstantPolicy()
			: ObservationSpec(FRLObservationSpec::MakeVector(2))
			, ActionSpec(FRLActionSpec::MakeDiscrete(3))
		{
		}

		virtual FRLPolicyCapabilities GetCapabilities() const override { return FRLPolicyCapabilities(); }
		virtual const FRLObservationSpec& GetObservationSpec() const override { return ObservationSpec; }
		virtual const FRLActionSpec& GetActionSpec() const override { return ActionSpec; }
		virtual void ResetEpisode(int32 EpisodeIndex, int32 Seed) override {}
		virtual void SetEvaluationMode(bool bEvaluation) override {}
		virtual uint32 GetModelGeneration() const override { return Generation; }

		virtual bool Decide(const FRLDecisionRequest& In, FRLDecisionResult& Out) override
		{
			FString Error;
			if (!RLPolicyValidation::ValidateRequest(In, ObservationSpec, ActionSpec, true, Error))
			{
				RLPolicyValidation::MakeInvalidResult(In, Error, Out);
				return false;
			}
			++DecideCalls;
			Out = FRLDecisionResult();
			Out.RequestId = In.RequestId;
			Out.Status = ERLDecisionStatus::Ok;
			Out.DiscreteAction = static_cast<int32>(In.RequestId % 3);
			return true;
		}

		FRLObservationSpec ObservationSpec;
		FRLActionSpec ActionSpec;
		uint32 Generation = 0;
		int32 DecideCalls = 0;
	};

	// --- Toy environments with explicit termination and truncation -------------------------------

	/** Four-cell chain: action 1 moves right, 0 left; the right end terminates; six steps truncate. */
	struct FRLChainEnvironment
	{
		int32 Position = 0;
		int32 Steps = 0;

		TArray<float> Observe() const
		{
			TArray<float> Observation;
			Observation.Init(0.0f, 4);
			Observation[Position] = 1.0f;
			return Observation;
		}

		void Step(int32 Action, float& OutReward, bool& bOutTerminated, bool& bOutTruncated)
		{
			Position = FMath::Clamp(Position + (Action == 1 ? 1 : -1), 0, 3);
			++Steps;
			bOutTerminated = Position == 3;
			bOutTruncated = !bOutTerminated && Steps >= 6;
			OutReward = bOutTerminated ? 1.0f : -0.05f;
		}

		void Reset()
		{
			Position = 0;
			Steps = 0;
		}
	};

	/** One-dimensional drift: the action pushes x; leaving [-0.45, 0.45] terminates; five steps truncate. */
	struct FRLDriftEnvironment
	{
		float X = 0.2f;
		int32 Steps = 0;

		TArray<float> Observe() const { return { X }; }

		void Step(float Action, float& OutReward, bool& bOutTerminated, bool& bOutTruncated)
		{
			X = 0.9f * X + 0.25f * Action;
			++Steps;
			bOutTerminated = FMath::Abs(X) > 0.45f;
			bOutTruncated = !bOutTerminated && Steps >= 5;
			OutReward = -FMath::Square(X - 0.3f);
		}

		void Reset()
		{
			X = 0.2f;
			Steps = 0;
		}
	};

	UDeepQLearningAgent* MakeDqnAgent(int32 Seed)
	{
		UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
		Agent->SetRandomSeed(Seed);
		Agent->ConfigureRainbow(/*Double*/ true, /*Dueling*/ false, /*Noisy*/ false, /*C51*/ false, /*NStep*/ 3);
		Agent->InitializeAgent({ 4, 8, 2 }, { ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
			ENNOptimizer::Adam, 0.01f, 0.9f, 1.0f, 0.05f, 0.97f, 4, 64, 10, 8,
			ENNWeightInit::He, ENNLossType::Huber_loss, 1.0f, 0.0f, false, -1.0f, 1.0f);
		return Agent;
	}

	UDDPGAgent* MakeDdpgAgent(int32 Seed)
	{
		UDDPGAgent* Agent = NewObject<UDDPGAgent>(GetTransientPackage());
		Agent->SetRandomSeed(Seed);
		Agent->InitializeAgent(
			{ 1, 8, 1 }, { 2, 8, 1 },
			{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Tanh },
			{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
			{ -1.0f }, { 1.0f }, ENNOptimizer::Adam,
			0.002f, 0.005f, 0.95f, 0.01f, 4, 64, 8, 0.1f);
		return Agent;
	}

	UPPOAgent* MakePpoAgent(int32 Seed)
	{
		UPPOAgent* Agent = NewObject<UPPOAgent>(GetTransientPackage());
		Agent->SetRandomSeed(Seed);
		Agent->InitializeAgent(
			{ 1, 8, 2 }, { 1, 8, 1 },
			{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
			{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
			{ -1.0f }, { 1.0f }, ENNOptimizer::Adam,
			0.0013f, 0.0021f, 0.93f, 0.87f, 0.17f, 0.013f, 0.65f,
			8, 4, 2, -4.5f, 0.8f);
		return Agent;
	}

	FRLTransitionRecord MakeDiscreteStep(const TArray<float>& Observation, int32 Action, float Reward,
		const TArray<float>& Next, bool bTerminated, bool bTruncated)
	{
		FRLTransitionRecord Step;
		Step.Observation = Observation;
		Step.DiscreteAction = Action;
		Step.Reward = Reward;
		Step.NextObservation = Next;
		Step.bTerminated = bTerminated;
		Step.bTruncated = bTruncated;
		return Step;
	}

	FRLTransitionRecord MakeContinuousStep(const TArray<float>& Observation, const TArray<float>& Action, float Reward,
		const TArray<float>& Next, bool bTerminated, bool bTruncated)
	{
		FRLTransitionRecord Step;
		Step.Observation = Observation;
		Step.ContinuousAction = Action;
		Step.Reward = Reward;
		Step.NextObservation = Next;
		Step.bTerminated = bTerminated;
		Step.bTruncated = bTruncated;
		return Step;
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLPolicyAsyncContractTest,
	"DeepRL.Policy.DefaultAsyncPathCompletesOnce",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLPolicyAsyncContractTest::RunTest(const FString& Parameters)
{
	using namespace RLPolicyAdapterTestHelpers;
	FRLTestConstantPolicy Policy;
	const FRLDecisionRequest Request = MakeRequest({ 0.5f, -0.5f });

	const uint64 First = Policy.BeginDecide(Request);
	const uint64 Second = Policy.BeginDecide(Request);
	const uint64 Third = Policy.BeginDecide(Request);
	TestTrue(TEXT("Identifiers are nonzero and monotonic"), First > 0 && Second > First && Third > Second);

	FRLDecisionResult Result;
	TestTrue(TEXT("A completed result is returned"), Policy.TryGetResult(Second, Result));
	TestEqual(TEXT("The result carries its identifier"), Result.RequestId, static_cast<int64>(Second));
	TestTrue(TEXT("The result is Ok"), Result.Status == ERLDecisionStatus::Ok);
	TestFalse(TEXT("A result is returned only once"), Policy.TryGetResult(Second, Result));
	TestFalse(TEXT("An unknown identifier returns nothing"), Policy.TryGetResult(Third + 100, Result));

	Policy.Cancel(Third + 100); // Unknown: must be a harmless no-op.
	Policy.Cancel(Third);
	TestTrue(TEXT("A cancelled request still reports once"), Policy.TryGetResult(Third, Result));
	TestTrue(TEXT("A cancelled request reports Cancelled"), Result.Status == ERLDecisionStatus::Cancelled);

	Policy.Generation = 1;
	TestTrue(TEXT("A result from before a reload is returned"), Policy.TryGetResult(First, Result));
	TestTrue(TEXT("A result from before a reload is Stale"), Result.Status == ERLDecisionStatus::Stale);

	const uint64 AfterReload = Policy.BeginDecide(Request);
	TestTrue(TEXT("A result after the reload is fresh"), Policy.TryGetResult(AfterReload, Result) && Result.Status == ERLDecisionStatus::Ok);

	FRLDecisionRequest Invalid = MakeRequest({ 1.0f });
	const uint64 InvalidId = Policy.BeginDecide(Invalid);
	TestTrue(TEXT("An invalid asynchronous request completes as Invalid"),
		Policy.TryGetResult(InvalidId, Result) && Result.Status == ERLDecisionStatus::Invalid);
	TestEqual(TEXT("Only valid requests reached Decide's model path"), Policy.DecideCalls, 4);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLDqnAdapterEquivalenceTest,
	"DeepRL.Policy.DQNAdapterMatchesDirectAgent",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLDqnAdapterEquivalenceTest::RunTest(const FString& Parameters)
{
	using namespace RLPolicyAdapterTestHelpers;
	UDeepQLearningAgent* Direct = MakeDqnAgent(2024);
	UDeepQLearningAgent* Wrapped = MakeDqnAgent(2024);
	FRLDqnPolicyAdapter Adapter(Wrapped, FRLObservationSpec::MakeVector(4), 2);
	FString Error;
	if (!TestTrue(TEXT("The DQN adapter is usable"), Adapter.IsUsable(Error)))
	{
		return false;
	}

	FRLChainEnvironment Environment;
	int32 Mismatches = 0;
	int32 Updates = 0;
	int32 Truncations = 0;
	for (int32 StepIndex = 0; StepIndex < 160; ++StepIndex)
	{
		const TArray<float> Observation = Environment.Observe();
		TArray<float> DirectQ;
		const int32 DirectAction = Direct->SelectAction(Observation, DirectQ);
		FRLDecisionResult Result;
		const bool bDecided = Adapter.Decide(MakeRequest(Observation), Result);
		Mismatches += (bDecided && Result.DiscreteAction == DirectAction && SameBits(Result.Scores, DirectQ)) ? 0 : 1;

		float Reward = 0.0f;
		bool bTerminated = false;
		bool bTruncated = false;
		Environment.Step(DirectAction, Reward, bTerminated, bTruncated);
		const TArray<float> Next = Environment.Observe();

		// Direct calls in the order BlueprintIntegration.md documents.
		Direct->StoreTransition(Observation, DirectAction, Reward, Next, bTerminated);
		if (bTruncated && !bTerminated)
		{
			Direct->NotifyEpisodeEnd();
		}
		Direct->UpdateEpsilon();
		const bool bDirectUpdated = Direct->TrainAgent();

		FRLUpdateReport Report;
		Mismatches += Adapter.RecordTransition(MakeDiscreteStep(Observation, DirectAction, Reward, Next, bTerminated, bTruncated), Error) ? 0 : 1;
		Mismatches += (Adapter.Update(Report) && Report.bUpdated == bDirectUpdated) ? 0 : 1;
		Updates += bDirectUpdated ? 1 : 0;
		Truncations += bTruncated ? 1 : 0;
		if (bTerminated || bTruncated)
		{
			Environment.Reset();
		}
	}
	TestEqual(TEXT("Every adapter action, Q-vector, record and update matches the direct agent"), Mismatches, 0);
	TestTrue(TEXT("The run exercised updates"), Updates > 10);
	TestTrue(TEXT("The run exercised truncations"), Truncations > 0);
	TestEqual(TEXT("Replay memories have the same size"), Wrapped->GetReplayBufferSize(), Direct->GetReplayBufferSize());
	TestEqual(TEXT("Epsilon decayed identically"), Wrapped->GetEpsilon(), Direct->GetEpsilon(), 0.0f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLContinuousAdapterEquivalenceTest,
	"DeepRL.Policy.DDPGAdapterMatchesDirectAgent",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLContinuousAdapterEquivalenceTest::RunTest(const FString& Parameters)
{
	using namespace RLPolicyAdapterTestHelpers;
	UDDPGAgent* Direct = MakeDdpgAgent(515);
	UDDPGAgent* Wrapped = MakeDdpgAgent(515);
	FRLContinuousPolicyAdapter Adapter(Wrapped);
	FString Error;
	if (!TestTrue(TEXT("The DDPG adapter is usable"), Adapter.IsUsable(Error)))
	{
		return false;
	}
	TestEqual(TEXT("The observation spec comes from the agent"), Adapter.GetObservationSpec().TotalElements(), static_cast<int64>(1));
	TestEqual(TEXT("The action spec comes from the agent"), Adapter.GetActionSpec().GetActionDimension(), 1);

	FRLDriftEnvironment Environment;
	int32 Mismatches = 0;
	int32 Updates = 0;
	for (int32 StepIndex = 0; StepIndex < 80; ++StepIndex)
	{
		const TArray<float> Observation = Environment.Observe();
		const TArray<float> DirectAction = Direct->SelectAction(Observation, true);
		FRLDecisionResult Result;
		const bool bDecided = Adapter.Decide(MakeRequest(Observation), Result);
		Mismatches += (bDecided && SameBits(Result.ContinuousAction, DirectAction)) ? 0 : 1;

		float Reward = 0.0f;
		bool bTerminated = false;
		bool bTruncated = false;
		Environment.Step(DirectAction[0], Reward, bTerminated, bTruncated);
		const TArray<float> Next = Environment.Observe();

		Direct->StoreTransition(Observation, DirectAction, Reward, Next, bTerminated);
		const bool bDirectUpdated = Direct->TrainAgent();
		FRLUpdateReport Report;
		Mismatches += Adapter.RecordTransition(MakeContinuousStep(Observation, Result.ContinuousAction, Reward, Next, bTerminated, bTruncated), Error) ? 0 : 1;
		Mismatches += (Adapter.Update(Report) && Report.bUpdated == bDirectUpdated) ? 0 : 1;
		Updates += bDirectUpdated ? 1 : 0;
		if (bTerminated || bTruncated)
		{
			Environment.Reset();
		}
	}
	TestEqual(TEXT("Every adapter action, record and update matches the direct agent"), Mismatches, 0);
	TestTrue(TEXT("The run exercised updates"), Updates > 10);
	TArray<float> WrappedLastAction, DirectLastAction;
	const FRLExperienceStore& WrappedStore = Wrapped->GetExperienceStore();
	const FRLExperienceStore& DirectStore = Direct->GetExperienceStore();
	TestTrue(TEXT("The stored executed actions are identical"),
		WrappedStore.GetCount() == DirectStore.GetCount() && WrappedStore.GetCount() > 0
		&& WrappedStore.CopyAction(WrappedStore.GetCount() - 1, WrappedLastAction)
		&& DirectStore.CopyAction(DirectStore.GetCount() - 1, DirectLastAction)
		&& SameBits(WrappedLastAction, DirectLastAction));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLPpoAdapterEquivalenceTest,
	"DeepRL.Policy.PPOAdapterMatchesDocumentedDirectCalls",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLPpoAdapterEquivalenceTest::RunTest(const FString& Parameters)
{
	using namespace RLPolicyAdapterTestHelpers;
	UPPOAgent* Direct = MakePpoAgent(7801);
	UPPOAgent* Wrapped = MakePpoAgent(7801);
	FRLPpoPolicyAdapter Adapter(Wrapped);
	FString Error;
	if (!TestTrue(TEXT("The PPO adapter is usable"), Adapter.IsUsable(Error)))
	{
		return false;
	}

	FRLDriftEnvironment Environment;
	int32 Mismatches = 0;
	int32 Truncations = 0;
	int32 Terminations = 0;
	for (int32 StepIndex = 0; StepIndex < 48; ++StepIndex)
	{
		const TArray<float> Observation = Environment.Observe();
		TArray<float> DirectAction;
		float LogProbability = 0.0f;
		float Value = 0.0f;
		Direct->SelectAction(Observation, false, DirectAction, LogProbability, Value);
		FRLDecisionResult Result;
		const bool bDecided = Adapter.Decide(MakeRequest(Observation), Result);
		Mismatches += (bDecided && SameBits(Result.ContinuousAction, DirectAction)) ? 0 : 1;

		float Reward = 0.0f;
		bool bTerminated = false;
		bool bTruncated = false;
		Environment.Step(DirectAction[0], Reward, bTerminated, bTruncated);
		const TArray<float> Next = Environment.Observe();

		// The documented adapter recipe, written out with direct agent calls.
		float StoredReward = Reward;
		bool bDone = bTerminated;
		if (bTruncated && !bTerminated)
		{
			float FinalValue = 0.0f;
			Direct->EvaluateStateValue(Next, FinalValue);
			StoredReward = static_cast<float>(static_cast<double>(Reward) + static_cast<double>(Direct->Gamma) * static_cast<double>(FinalValue));
			bDone = true;
		}
		Mismatches += Direct->StoreTransition(Observation, DirectAction, StoredReward, bDone, LogProbability, Value) ? 0 : 1;
		bool bDirectUpdated = false;
		if (Direct->IsReadyToTrain())
		{
			bDirectUpdated = Direct->TrainAgent(Next, bDone);
			Mismatches += bDirectUpdated ? 0 : 1;
		}

		FRLUpdateReport Report;
		Mismatches += Adapter.RecordTransition(MakeContinuousStep(Observation, Result.ContinuousAction, Reward, Next, bTerminated, bTruncated), Error) ? 0 : 1;
		Mismatches += (Adapter.Update(Report) && Report.bUpdated == bDirectUpdated) ? 0 : 1;
		Truncations += bTruncated ? 1 : 0;
		Terminations += bTerminated ? 1 : 0;
		if (bTerminated || bTruncated)
		{
			Environment.Reset();
		}
	}
	TestEqual(TEXT("Every adapter action, record and update matches the documented direct calls"), Mismatches, 0);
	TestTrue(TEXT("The run exercised time-limit truncations"), Truncations > 0);
	TestTrue(TEXT("The run exercised several updates"), Direct->GetUpdateCounter() >= 4);
	TestEqual(TEXT("Both agents ran the same number of updates"), Wrapped->GetUpdateCounter(), Direct->GetUpdateCounter());
	TestTrue(TEXT("Both actors end with identical outputs"),
		SameBits(Wrapped->Get_actor_network()->Predict({ 0.1f }), Direct->Get_actor_network()->Predict({ 0.1f })));
	TestTrue(TEXT("The run exercised terminations"), Terminations > 0);

	// A step the adapter did not select is refused: the log probability would not belong to it.
	FRLDecisionResult Result;
	Adapter.Decide(MakeRequest({ 0.0f }), Result);
	TArray<float> OtherAction = Result.ContinuousAction;
	OtherAction[0] = OtherAction[0] > 0.0f ? OtherAction[0] - 0.01f : OtherAction[0] + 0.01f;
	TestFalse(TEXT("An action that was not selected is refused"),
		Adapter.RecordTransition(MakeContinuousStep({ 0.0f }, OtherAction, 0.0f, { 0.0f }, false, false), Error));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLPolicyInvalidRequestTest,
	"DeepRL.Policy.InvalidRequestsNeverReachTheAgent",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLPolicyInvalidRequestTest::RunTest(const FString& Parameters)
{
	using namespace RLPolicyAdapterTestHelpers;
	const float NaN = std::numeric_limits<float>::quiet_NaN();
	const float Infinity = std::numeric_limits<float>::infinity();

	UDeepQLearningAgent* Direct = MakeDqnAgent(31);
	UDeepQLearningAgent* Wrapped = MakeDqnAgent(31);
	FRLDqnPolicyAdapter Adapter(Wrapped, FRLObservationSpec::MakeVector(4), 2);

	TArray<FRLDecisionRequest> Invalid;
	Invalid.Add(MakeRequest({ 1.0f, 0.0f, 0.0f }));
	Invalid.Add(MakeRequest({ 1.0f, 0.0f, 0.0f, 0.0f, 0.0f }));
	Invalid.Add(MakeRequest({ 1.0f, NaN, 0.0f, 0.0f }));
	Invalid.Add(MakeRequest({ 1.0f, 0.0f, Infinity, 0.0f }));
	{
		FRLDecisionRequest Request = MakeRequest({ 1.0f, 0.0f, 0.0f, 0.0f });
		Request.LegalActionMask = { 1 };
		Invalid.Add(Request);
		Request.LegalActionMask = { 1, 2 };
		Invalid.Add(Request);
		Request.LegalActionMask = { 0, 0 };
		Invalid.Add(Request);
		Request.LegalActionMask = { 1, 0 }; // Well formed, but the DQN selection cannot exclude actions.
		Invalid.Add(Request);
		Request.LegalActionMask.Reset();
		Request.Task = ERLDecisionTask::Choice;
		Invalid.Add(Request);
	}
	for (int32 Index = 0; Index < Invalid.Num(); ++Index)
	{
		FRLDecisionResult Result;
		TestFalse(FString::Printf(TEXT("Invalid request %d is refused"), Index), Adapter.Decide(Invalid[Index], Result));
		TestTrue(FString::Printf(TEXT("Invalid request %d reports Invalid"), Index), Result.Status == ERLDecisionStatus::Invalid);
		TestFalse(FString::Printf(TEXT("Invalid request %d explains itself"), Index), Result.Error.IsEmpty());
	}

	// No refused request consumed agent randomness: the next decisions match an untouched twin.
	FRLDecisionRequest AllLegal = MakeRequest({ 1.0f, 0.0f, 0.0f, 0.0f });
	AllLegal.LegalActionMask = { 1, 1 };
	int32 Mismatches = 0;
	for (int32 Repeat = 0; Repeat < 20; ++Repeat)
	{
		TArray<float> DirectQ;
		const int32 DirectAction = Direct->SelectAction(AllLegal.Observation, DirectQ);
		FRLDecisionResult Result;
		Mismatches += (Adapter.Decide(AllLegal, Result) && Result.DiscreteAction == DirectAction) ? 0 : 1;
	}
	TestEqual(TEXT("Refused requests left the agent's random stream untouched"), Mismatches, 0);

	// Malformed transitions never reach replay memory either.
	FString Error;
	const int32 ReplayBefore = Wrapped->GetReplayBufferSize();
	const TArray<float> Observation = { 1.0f, 0.0f, 0.0f, 0.0f };
	TestFalse(TEXT("An out-of-range action is refused"), Adapter.RecordTransition(MakeDiscreteStep(Observation, 2, 0.0f, Observation, false, false), Error));
	TestFalse(TEXT("A non-finite reward is refused"), Adapter.RecordTransition(MakeDiscreteStep(Observation, 0, NaN, Observation, false, false), Error));
	TestFalse(TEXT("A short next observation is refused"), Adapter.RecordTransition(MakeDiscreteStep(Observation, 0, 0.0f, { 1.0f }, false, false), Error));
	FRLTransitionRecord Mixed = MakeDiscreteStep(Observation, 0, 0.0f, Observation, false, false);
	Mixed.ContinuousAction = { 0.5f };
	TestFalse(TEXT("A discrete step with a continuous action is refused"), Adapter.RecordTransition(Mixed, Error));
	TestEqual(TEXT("Replay memory is unchanged"), Wrapped->GetReplayBufferSize(), ReplayBefore);

	// The PPO adapter refuses too, and leaves no pending selection behind (the agent could not save otherwise).
	UPPOAgent* Ppo = MakePpoAgent(55);
	FRLPpoPolicyAdapter PpoAdapter(Ppo);
	FRLDecisionResult Result;
	TestFalse(TEXT("PPO refuses a wrong observation size"), PpoAdapter.Decide(MakeRequest({ 0.1f, 0.2f }), Result));
	TestFalse(TEXT("PPO refuses a non-finite observation"), PpoAdapter.Decide(MakeRequest({ NaN }), Result));
	FRLDecisionRequest PpoMask = MakeRequest({ 0.1f });
	PpoMask.LegalActionMask = { 1 };
	TestFalse(TEXT("PPO refuses a mask on a continuous action"), PpoAdapter.Decide(PpoMask, Result));
	const FString SavePrefix = FString(Folder) / TEXT("PpoAfterInvalid");
	TestTrue(TEXT("No refused request left a pending PPO selection"), Ppo->SaveAgent(SavePrefix));
	DeleteFolder();
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLPolicyEvaluationModeTest,
	"DeepRL.Policy.EvaluationModeRecordsAndUpdatesNothing",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLPolicyEvaluationModeTest::RunTest(const FString& Parameters)
{
	using namespace RLPolicyAdapterTestHelpers;
	FString Error;

	// DQN: warm up until updates run, then freeze through the adapter.
	UDeepQLearningAgent* Dqn = MakeDqnAgent(77);
	FRLDqnPolicyAdapter DqnAdapter(Dqn, FRLObservationSpec::MakeVector(4), 2);
	FRLChainEnvironment Chain;
	bool bWarm = false;
	for (int32 StepIndex = 0; StepIndex < 40; ++StepIndex)
	{
		const TArray<float> Observation = Chain.Observe();
		FRLDecisionResult Result;
		DqnAdapter.Decide(MakeRequest(Observation), Result);
		float Reward = 0.0f;
		bool bTerminated = false;
		bool bTruncated = false;
		Chain.Step(Result.DiscreteAction, Reward, bTerminated, bTruncated);
		DqnAdapter.RecordTransition(MakeDiscreteStep(Observation, Result.DiscreteAction, Reward, Chain.Observe(), bTerminated, bTruncated), Error);
		FRLUpdateReport Report;
		DqnAdapter.Update(Report);
		bWarm = bWarm || Report.bUpdated;
		if (bTerminated || bTruncated)
		{
			Chain.Reset();
		}
	}
	TestTrue(TEXT("The DQN agent was updating before evaluation"), bWarm);

	DqnAdapter.SetEvaluationMode(true);
	TestTrue(TEXT("Evaluation goes through the agent's own function"), Dqn->IsEvaluationMode() && !Dqn->IsTraining());
	const TArray<float> Probe = { 1.0f, 0.0f, 0.0f, 0.0f };
	TArray<float> QBefore;
	Dqn->SelectAction(Probe, QBefore);
	const int32 ReplayBefore = Dqn->GetReplayBufferSize();
	const float EpsilonBefore = Dqn->GetEpsilon();
	for (int32 Repeat = 0; Repeat < 10; ++Repeat)
	{
		TestFalse(TEXT("Evaluation refuses to record"), DqnAdapter.RecordTransition(MakeDiscreteStep(Probe, 1, 1.0f, Probe, false, false), Error));
		FRLUpdateReport Report;
		TestTrue(TEXT("Evaluation update is not an error"), DqnAdapter.Update(Report));
		TestFalse(TEXT("Evaluation performs no update"), Report.bUpdated);
	}
	TArray<float> QAfter;
	Dqn->SelectAction(Probe, QAfter);
	TestEqual(TEXT("Replay memory is unchanged in evaluation"), Dqn->GetReplayBufferSize(), ReplayBefore);
	TestEqual(TEXT("Epsilon is unchanged in evaluation"), Dqn->GetEpsilon(), EpsilonBefore, 0.0f);
	TestTrue(TEXT("Q-values are unchanged in evaluation"), SameBits(QBefore, QAfter));

	DqnAdapter.SetEvaluationMode(false);
	TestFalse(TEXT("Leaving evaluation goes through the agent"), Dqn->IsEvaluationMode());

	// DDPG: the same guard on the continuous adapter.
	UDDPGAgent* Ddpg = MakeDdpgAgent(78);
	FRLContinuousPolicyAdapter DdpgAdapter(Ddpg);
	DdpgAdapter.SetEvaluationMode(true);
	TestTrue(TEXT("DDPG evaluation goes through the agent"), Ddpg->bEvaluationMode);
	TestFalse(TEXT("DDPG evaluation refuses to record"), DdpgAdapter.RecordTransition(MakeContinuousStep({ 0.1f }, { 0.2f }, 0.0f, { 0.1f }, false, false), Error));
	TestEqual(TEXT("DDPG replay is unchanged"), Ddpg->GetReplayBufferSize(), 0);
	FRLDecisionResult DdpgFirst;
	FRLDecisionResult DdpgSecond;
	DdpgAdapter.Decide(MakeRequest({ 0.1f }), DdpgFirst);
	DdpgAdapter.Decide(MakeRequest({ 0.1f }), DdpgSecond);
	TestTrue(TEXT("DDPG evaluation decisions are deterministic"), SameBits(DdpgFirst.ContinuousAction, DdpgSecond.ContinuousAction));

	// PPO: evaluation decisions leave no pending selection and nothing is recorded.
	UPPOAgent* Ppo = MakePpoAgent(79);
	FRLPpoPolicyAdapter PpoAdapter(Ppo);
	PpoAdapter.SetEvaluationMode(true);
	FRLDecisionResult PpoResult;
	TestTrue(TEXT("PPO decides in evaluation"), PpoAdapter.Decide(MakeRequest({ 0.1f }), PpoResult));
	TestFalse(TEXT("PPO evaluation refuses to record"),
		PpoAdapter.RecordTransition(MakeContinuousStep({ 0.1f }, PpoResult.ContinuousAction, 0.0f, { 0.1f }, false, false), Error));
	TestEqual(TEXT("PPO rollout is unchanged"), Ppo->GetRolloutSize(), 0);
	TestTrue(TEXT("PPO evaluation leaves no pending selection"), Ppo->SaveAgent(FString(Folder) / TEXT("PpoEvaluation")));
	DeleteFolder();
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLAgentPolicyBlueprintWrapperTest,
	"DeepRL.Policy.BlueprintWrapperForwardsAndMarksStaleResults",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLAgentPolicyBlueprintWrapperTest::RunTest(const FString& Parameters)
{
	using namespace RLPolicyAdapterTestHelpers;
	DeleteFolder();
	FString Error;
	TestNull(TEXT("A null agent gives no policy"), URLAgentPolicy::CreateDqnPolicy(nullptr, FRLObservationSpec::MakeVector(4), 2, Error));
	TestFalse(TEXT("A null agent is explained"), Error.IsEmpty());
	Error.Reset();
	UDeepQLearningAgent* Agent = MakeDqnAgent(91);
	TestNull(TEXT("An invalid spec gives no policy"), URLAgentPolicy::CreateDqnPolicy(Agent, FRLObservationSpec(), 2, Error));

	URLAgentPolicy* Policy = URLAgentPolicy::CreateDqnPolicy(Agent, FRLObservationSpec::MakeVector(4), 2, Error);
	if (!TestNotNull(TEXT("A DQN policy object is created"), Policy))
	{
		return false;
	}
	TestTrue(TEXT("The wrapper reports learning capabilities"), Policy->K2_GetCapabilities().bCanLearn);
	TestEqual(TEXT("The wrapper exposes the action spec"), Policy->K2_GetActionSpec().NumActions, 2);

	const FRLDecisionRequest Request = MakeRequest({ 0.0f, 1.0f, 0.0f, 0.0f });
	const FRLDecisionResult Immediate = Policy->K2_Decide(Request);
	TestTrue(TEXT("Blueprint Decide answers"), Immediate.Status == ERLDecisionStatus::Ok && Immediate.Scores.Num() == 2);

	const FString Prefix = FString(Folder) / TEXT("Wrapper");
	TestTrue(TEXT("Blueprint Save works"), Policy->K2_Save(Prefix, Error));
	const int64 Pending = Policy->K2_BeginDecide(Request);
	TestTrue(TEXT("Blueprint Begin Decide returns an identifier"), Pending > 0);
	TestTrue(TEXT("Blueprint Load works"), Policy->K2_Load(Prefix, Error));
	FRLDecisionResult Late;
	TestTrue(TEXT("The pending result is returned"), Policy->K2_TryGetResult(Pending, Late));
	TestTrue(TEXT("A result issued before the reload is Stale"), Late.Status == ERLDecisionStatus::Stale);
	TestFalse(TEXT("An unknown Blueprint identifier returns nothing"), Policy->K2_TryGetResult(-5, Late));
	Policy->K2_Cancel(-5);

	FRLTransitionRecord Step = MakeDiscreteStep(Request.Observation, Immediate.DiscreteAction, 0.0f, Request.Observation, false, true);
	TestTrue(TEXT("Blueprint Record Transition forwards"), Policy->K2_RecordTransition(Step, Error));
	FRLUpdateReport Report;
	TestTrue(TEXT("Blueprint Update forwards"), Policy->K2_Update(Report));

	// A wrapper keeps the requested evaluation mode across a load, which itself returns DQN to training.
	Policy->K2_SetEvaluationMode(true);
	TestTrue(TEXT("Evaluation survives a reload"), Policy->K2_Load(Prefix, Error) && Agent->IsEvaluationMode());
	DeleteFolder();
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
