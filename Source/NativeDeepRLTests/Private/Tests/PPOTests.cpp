// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "PPOAgent.h"
#include "UNeuralNetwork.h"
#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/Crc.h"
#include "Misc/OutputDeviceRedirector.h"

#include <cmath>
#include <limits>


namespace DeepRLPPOCaptureHelpers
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
}

namespace DeepRLPPOTestHelpers
{
	/** Reads one rollout transition through the store accessor (the rollout is no longer an array of structs). */
	FPPOTransition Rollout_transition(const UPPOAgent& Agent, int32 Index)
	{
		FPPOTransition Transition;
		Agent.Get_rollout_transition(Index, Transition);
		return Transition;
	}

	bool Is_finite_array(const TArray<float>& Values)
	{
		for (const float Value : Values)
		{
			if (!FMath::IsFinite(Value))
			{
				return false;
			}
		}
		return true;
	}

	bool Initialize_one_dimensional_agent(
		UPPOAgent* Agent,
		int32 Seed,
		int32 In_rollout_capacity,
		int32 In_minibatch_size,
		int32 In_update_epochs,
		ENNOptimizer In_optimizer = ENNOptimizer::Adam,
		float In_actor_learning_rate = 0.001f,
		float In_value_learning_rate = 0.001f,
		float In_entropy_coefficient = 0.0f)
	{
		if (Agent == nullptr)
		{
			return false;
		}

		Agent->SetRandomSeed(Seed);
		Agent->InitializeAgent(
			{ 1, 8, 2 },
			{ 1, 8, 1 },
			{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
			{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
			{ -1.0f },
			{ 1.0f },
			In_optimizer,
			In_actor_learning_rate,
			In_value_learning_rate,
			0.99f,
			0.95f,
			0.2f,
			In_entropy_coefficient,
			0.5f,
			In_rollout_capacity,
			In_minibatch_size,
			In_update_epochs,
			-5.0f,
			1.0f);
		return Agent->IsInitialized();
	}

	bool Collect_terminal_bandit_rollout(
		UPPOAgent* Agent,
		const TArray<float>& State,
		float Optimal_action)
	{
		if (Agent == nullptr || !Agent->IsInitialized())
		{
			return false;
		}

		int32 Safety_count = 0;
		while (!Agent->IsReadyToTrain() && Safety_count <= Agent->Rollout_capacity)
		{
			TArray<float> Action;
			float Log_probability = 0.0f;
			float Value = 0.0f;
			if (!Agent->SelectAction(State, false, Action, Log_probability, Value)
				|| Action.Num() != 1)
			{
				return false;
			}

			const float Reward = -FMath::Square(Action[0] - Optimal_action);
			if (!Agent->StoreTransition(State, Action, Reward, true, Log_probability, Value))
			{
				return false;
			}
			++Safety_count;
		}
		return Agent->IsReadyToTrain();
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLPPOStateValueQueryTest,
	"DeepRL.PPO.StateValueQueryPreservesPolicyState",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLPPOStateValueQueryTest::RunTest(const FString& Parameters)
{
	UPPOAgent* Agent = NewObject<UPPOAgent>();
	UPPOAgent* Reference = NewObject<UPPOAgent>();
	float Queried_value = 123.0f;
	TestFalse(TEXT("Uninitialized query is rejected"), Agent->EvaluateStateValue({ 0.25f }, Queried_value));
	TestEqual(TEXT("Rejected query clears its output"), Queried_value, 0.0f);
	if (!TestTrue(TEXT("Agent initializes"), DeepRLPPOTestHelpers::Initialize_one_dimensional_agent(Agent, 741, 8, 4, 2))
		|| !TestTrue(TEXT("Reference initializes"), DeepRLPPOTestHelpers::Initialize_one_dimensional_agent(Reference, 741, 8, 4, 2)))
	{
		return false;
	}
	const TArray<float> State = { 0.25f };
	const float Expected_value = Reference->Get_value_network()->Predict(State)[0];
	TestTrue(TEXT("State value can be queried"), Agent->EvaluateStateValue(State, Queried_value));
	TestEqual(TEXT("Query matches the value network"), Queried_value, Expected_value);
	TestFalse(TEXT("Wrong state dimension is rejected"), Agent->EvaluateStateValue({}, Queried_value));
	TestFalse(TEXT("NaN state is rejected"), Agent->EvaluateStateValue({ std::numeric_limits<float>::quiet_NaN() }, Queried_value));
	TestEqual(TEXT("Invalid state clears the result"), Queried_value, 0.0f);
	TestEqual(TEXT("Query collects no transition"), Agent->GetRolloutSize(), 0);
	TestEqual(TEXT("Query performs no update"), Agent->GetUpdateCounter(), 0);
	for (int32 Index = 0; Index < 3; ++Index)
	{
		TArray<float> Action, Reference_action;
		float Log_probability, Value, Reference_log_probability, Reference_value;
		TestTrue(TEXT("Repeated query succeeds"), Agent->EvaluateStateValue(State, Queried_value));
		TestTrue(TEXT("Agent selects an action"), Agent->SelectAction(State, false, Action, Log_probability, Value));
		TestTrue(TEXT("Reference selects an action"), Reference->SelectAction(State, false, Reference_action, Reference_log_probability, Reference_value));
		TestTrue(TEXT("Queries preserve the policy random stream"), Action == Reference_action);
		TestEqual(TEXT("Policy density is unchanged"), Log_probability, Reference_log_probability);
		TestEqual(TEXT("Policy value is unchanged"), Value, Reference_value);
		TestTrue(TEXT("Query while a policy sample is pending succeeds"), Agent->EvaluateStateValue({ -0.5f }, Queried_value));
		TestTrue(TEXT("Original pending action remains storable"), Agent->StoreTransition(State, Action, 1.0f, false, Log_probability, Value));
		TestTrue(TEXT("Reference action is storable"), Reference->StoreTransition(State, Reference_action, 1.0f, false, Reference_log_probability, Reference_value));
	}
	TestEqual(TEXT("Only explicit transitions were collected"), Agent->GetRolloutSize(), 3);
	TestEqual(TEXT("Updates remain unchanged"), Agent->GetUpdateCounter(), 0);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLPPOActionAndLogProbabilityTest,
	"DeepRL.PPO.SquashedActionAndLogProbability",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLPPOActionAndLogProbabilityTest::RunTest(const FString& Parameters)
{
	const TArray<float> Mu = { 0.2f, -0.4f };
	const TArray<float> Raw_log_std = { -0.7f, 0.3f };
	const TArray<float> Epsilon = { 0.5f, -1.2f };
	const TArray<float> Action_low = { -2.0f, 10.0f };
	const TArray<float> Action_high = { 3.0f, 20.0f };
	constexpr float Stability_epsilon = 1.e-6f;

	FPPOPolicySample First_sample;
	FPPOPolicySample Second_sample;
	if (!TestTrue(TEXT("A controlled PPO squashed-Gaussian sample succeeds"),
		UPPOAgent::Build_squashed_action_and_log_probability(
			Mu, Raw_log_std, Epsilon, Action_low, Action_high,
			-20.0f, 2.0f, Stability_epsilon, First_sample))
		|| !TestTrue(TEXT("Repeating the controlled sample succeeds"),
			UPPOAgent::Build_squashed_action_and_log_probability(
				Mu, Raw_log_std, Epsilon, Action_low, Action_high,
				-20.0f, 2.0f, Stability_epsilon, Second_sample)))
	{
		return false;
	}

	if (!TestEqual(TEXT("The sample contains one value per action dimension"),
		First_sample.Normalized_action.Num(), 2))
	{
		return false;
	}

	float Expected_log_probability = 0.0f;
	for (int32 Index = 0; Index < Mu.Num(); ++Index)
	{
		const float Expected_log_std = FMath::Clamp(Raw_log_std[Index], -20.0f, 2.0f);
		const float Expected_standard_deviation = FMath::Exp(Expected_log_std);
		const float Expected_pre_tanh = Mu[Index] + Expected_standard_deviation * Epsilon[Index];
		const float Expected_normalized = FMath::Tanh(Expected_pre_tanh);
		const float Expected_scale = 0.5f * (Action_high[Index] - Action_low[Index]);
		const float Expected_physical = Action_low[Index]
			+ 0.5f * (Expected_normalized + 1.0f) * (Action_high[Index] - Action_low[Index]);

		TestTrue(TEXT("Every normalized action is inside [-1, 1]"),
			First_sample.Normalized_action[Index] >= -1.0f
			&& First_sample.Normalized_action[Index] <= 1.0f);
		TestTrue(TEXT("Every physical action respects its environment bounds"),
			First_sample.Physical_action[Index] >= Action_low[Index]
			&& First_sample.Physical_action[Index] <= Action_high[Index]);
		TestEqual(TEXT("The reparameterized pre-tanh action is exact"),
			First_sample.Pre_tanh_action[Index], Expected_pre_tanh, 1.e-6f);
		TestEqual(TEXT("The normalized action is tanh of the pre-tanh action"),
			First_sample.Normalized_action[Index], Expected_normalized, 1.e-6f);
		TestEqual(TEXT("Physical scaling follows the continuous-action contract"),
			First_sample.Physical_action[Index], Expected_physical, 1.e-6f);
		TestEqual(TEXT("Explicit epsilon reproduces the normalized action exactly"),
			Second_sample.Normalized_action[Index], First_sample.Normalized_action[Index], 0.0f);
		TestEqual(TEXT("Explicit epsilon reproduces the physical action exactly"),
			Second_sample.Physical_action[Index], First_sample.Physical_action[Index], 0.0f);

		Expected_log_probability += -0.5f * (
			FMath::Square(Epsilon[Index]) + 2.0f * Expected_log_std + FMath::Loge(2.0f * PI));
		Expected_log_probability -= FMath::Loge(
			1.0f - FMath::Square(Expected_normalized) + Stability_epsilon);
		Expected_log_probability -= FMath::Loge(Expected_scale);
	}

	TestTrue(TEXT("The corrected physical-density log probability is finite"),
		FMath::IsFinite(First_sample.Log_probability));
	TestEqual(TEXT("The corrected log probability includes tanh and physical-scale Jacobians"),
		First_sample.Log_probability, Expected_log_probability, 2.e-5f);
	TestEqual(TEXT("Explicit epsilon reproduces the corrected log probability exactly"),
		Second_sample.Log_probability, First_sample.Log_probability, 0.0f);

	FPPOPolicySample Saturated_sample;
	const float Saturated_pre_tanh = FMath::Exp(2.0f) * 2.0f;
	if (!TestTrue(TEXT("A saturated fixed-epsilon sample remains valid"),
		UPPOAgent::Build_squashed_action_and_log_probability(
			{ 0.0f }, { 2.0f }, { 2.0f }, { -1.0f }, { 1.0f },
			-20.0f, 2.0f, Stability_epsilon, Saturated_sample)))
	{
		return false;
	}
	const float Saturated_normalized = FMath::Tanh(Saturated_pre_tanh);
	const float Saturated_expected_log_probability =
		-0.5f * (4.0f + 4.0f + FMath::Loge(2.0f * PI))
		- FMath::Loge(1.0f - FMath::Square(Saturated_normalized) + Stability_epsilon);
	TestEqual(TEXT("Saturation preserves the original reparameterized pre-tanh sample"),
		Saturated_sample.Pre_tanh_action[0], Saturated_pre_tanh, 1.e-5f);
	TestEqual(TEXT("Saturated log probability still uses the supplied Gaussian epsilon"),
		Saturated_sample.Log_probability, Saturated_expected_log_probability, 2.e-4f);

	UPPOAgent* Saturated_agent = NewObject<UPPOAgent>(GetTransientPackage());
	Saturated_agent->SetRandomSeed(7101);
	Saturated_agent->InitializeAgent(
		{ 1, 2 }, { 1, 1 },
		{ ENNActivationFunction::Linear }, { ENNActivationFunction::Linear },
		{ -1.0f }, { 1.0f }, ENNOptimizer::SGD,
		0.001f, 0.001f, 0.99f, 0.95f, 0.2f, 0.0f, 0.5f,
		1025, 1, 1, -5.0f, 1.0f);
	if (!Saturated_agent->IsInitialized())
	{
		return false;
	}
	Saturated_agent->Get_actor_network()->SetMeanWeight(0, 0, 0, 0.0f);
	Saturated_agent->Get_actor_network()->SetMeanBias(0, 0, 10.0f);
	Saturated_agent->Get_actor_network()->SetMeanWeight(0, 1, 0, 0.0f);
	Saturated_agent->Get_actor_network()->SetMeanBias(0, 1, -2.0f);
	TArray<float> Saturated_action;
	float Saturated_log_probability = 0.0f;
	float Saturated_value = 0.0f;
	if (!Saturated_agent->SelectAction(
		{ 1.0f }, true, Saturated_action, Saturated_log_probability, Saturated_value)
		|| !Saturated_agent->StoreTransition(
			{ 1.0f }, Saturated_action, 0.0f, true,
			Saturated_log_probability, Saturated_value))
	{
		return false;
	}
	TestEqual(TEXT("StoreTransition retains SelectAction's exact saturated pre-tanh sample"),
		DeepRLPPOTestHelpers::Rollout_transition(*Saturated_agent, 0).Pre_tanh_action[0], 10.0f, 0.0f);

	Saturated_agent->ClearRollout();
	TArray<float> First_queued_action;
	float First_queued_log_probability = 0.0f;
	float First_queued_value = 0.0f;
	for (int32 Selection_index = 0; Selection_index < 1025; ++Selection_index)
	{
		TArray<float> Queued_action;
		float Queued_log_probability = 0.0f;
		float Queued_value = 0.0f;
		if (!Saturated_agent->SelectAction(
			{ static_cast<float>(Selection_index) }, true,
			Queued_action, Queued_log_probability, Queued_value))
		{
			return false;
		}
		if (Selection_index == 0)
		{
			First_queued_action = Queued_action;
			First_queued_log_probability = Queued_log_probability;
			First_queued_value = Queued_value;
		}
	}
	if (!TestTrue(TEXT("A full vectorized selection queue retains its oldest exact sample"),
		Saturated_agent->StoreTransition(
			{ 0.0f }, First_queued_action, 0.0f, true,
			First_queued_log_probability, First_queued_value)))
	{
		return false;
	}
	TestEqual(TEXT("The oldest queued saturated action retains its original pre-tanh value"),
		DeepRLPPOTestHelpers::Rollout_transition(*Saturated_agent, 0).Pre_tanh_action[0], 10.0f, 0.0f);
	Saturated_agent->ClearRollout();
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLPPOGeneralizedAdvantageEstimationTest,
	"DeepRL.PPO.GeneralizedAdvantageEstimation",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLPPOGeneralizedAdvantageEstimationTest::RunTest(const FString& Parameters)
{
	const TArray<float> Rewards = { 1.0f, 2.0f, 3.0f, 4.0f };
	const TArray<float> Values = { 0.5f, 1.0f, 1.5f, 2.0f };
	const TArray<bool> Is_done = { false, true, false, false };
	TArray<float> Advantages;
	TArray<float> Returns;
	if (!TestTrue(TEXT("GAE succeeds across an internal episode boundary"),
		UPPOAgent::Compute_generalized_advantage_estimation(
			Rewards, Is_done, Values, 2.5f, 0.9f, 0.8f, Advantages, Returns)))
	{
		return false;
	}

	const TArray<float> Expected_advantages = { 2.12f, 1.0f, 6.36f, 4.25f };
	const TArray<float> Expected_returns = { 2.62f, 2.0f, 7.86f, 6.25f };
	if (!TestEqual(TEXT("GAE returns one advantage per transition"), Advantages.Num(), 4)
		|| !TestEqual(TEXT("GAE returns one target per transition"), Returns.Num(), 4))
	{
		return false;
	}
	for (int32 Index = 0; Index < Advantages.Num(); ++Index)
	{
		TestEqual(TEXT("Hand-calculated GAE advantage matches"),
			Advantages[Index], Expected_advantages[Index], 1.e-5f);
		TestEqual(TEXT("Return equals advantage plus stored value"),
			Returns[Index], Expected_returns[Index], 1.e-5f);
	}

	const TArray<bool> Terminal_ending = { false, true, false, true };
	TArray<float> Terminal_advantages;
	TArray<float> Terminal_returns;
	if (!TestTrue(TEXT("GAE accepts a terminal final transition"),
		UPPOAgent::Compute_generalized_advantage_estimation(
			Rewards, Terminal_ending, Values, 99.0f, 0.9f, 0.8f,
			Terminal_advantages, Terminal_returns)))
	{
		return false;
	}
	TestEqual(TEXT("A terminal final transition masks the supplied bootstrap"),
		Terminal_advantages[3], 2.0f, 1.e-5f);
	TestEqual(TEXT("The step before a terminal transition uses its stored value"),
		Terminal_advantages[2], 4.74f, 1.e-5f);
	TestEqual(TEXT("The earlier terminal boundary prevents cross-episode leakage"),
		Terminal_advantages[1], 1.0f, 1.e-5f);

	TArray<float> Constant_advantages = { 3.0f, 3.0f, 3.0f };
	if (!TestTrue(TEXT("Near-zero-variance advantage normalization succeeds"),
		UPPOAgent::Normalize_advantages(Constant_advantages)))
	{
		return false;
	}
	for (const float Advantage : Constant_advantages)
	{
		TestTrue(TEXT("Constant normalized advantages remain finite"), FMath::IsFinite(Advantage));
		TestEqual(TEXT("Constant normalized advantages become zero"), Advantage, 0.0f, 0.0f);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLPPOClippedObjectiveBranchesTest,
	"DeepRL.PPO.ClippedObjectiveBranches",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLPPOClippedObjectiveBranchesTest::RunTest(const FString& Parameters)
{
	auto Check_case = [this](
		float Ratio,
		float Advantage,
		float Expected_objective,
		float Expected_gradient,
		const TCHAR* Description)
	{
		float Computed_ratio = 0.0f;
		float Objective = 0.0f;
		float Gradient = 0.0f;
		float Approximate_kl = 0.0f;
		if (!TestTrue(FString::Printf(TEXT("%s computes successfully"), Description),
			UPPOAgent::Compute_clipped_objective(
				FMath::Loge(Ratio), 0.0f, Advantage, 0.2f,
				Computed_ratio, Objective, Gradient, Approximate_kl)))
		{
			return false;
		}
		TestEqual(FString::Printf(TEXT("%s preserves the probability ratio"), Description),
			Computed_ratio, Ratio, 1.e-6f);
		TestEqual(FString::Printf(TEXT("%s selects the expected objective branch"), Description),
			Objective, Expected_objective, 1.e-5f);
		TestEqual(FString::Printf(TEXT("%s has the expected ascent derivative"), Description),
			Gradient, Expected_gradient, 1.e-5f);
		TestTrue(FString::Printf(TEXT("%s reports a finite KL sample"), Description),
			FMath::IsFinite(Approximate_kl));
		return true;
	};

	if (!Check_case(1.3f, 2.0f, 2.4f, 0.0f, TEXT("Positive advantage above the upper clip"))
		|| !Check_case(0.7f, 2.0f, 1.4f, 1.4f, TEXT("Positive advantage below the clip interval"))
		|| !Check_case(0.7f, -2.0f, -1.6f, 0.0f, TEXT("Negative advantage below the lower clip"))
		|| !Check_case(1.3f, -2.0f, -2.6f, -2.6f, TEXT("Negative advantage above the clip interval")))
	{
		return false;
	}

	// These values are extreme enough to exercise log-ratio clamping while remaining
	// inside the agent's documented corruption guard for individual stored scalars.
	for (const float Extreme_new_log_probability : { -1.e19f, 1.e19f })
	{
		float Ratio = 0.0f;
		float Objective = 0.0f;
		float Gradient = 0.0f;
		float Approximate_kl = 0.0f;
		if (!TestTrue(TEXT("An extreme finite log-ratio is handled safely"),
			UPPOAgent::Compute_clipped_objective(
				Extreme_new_log_probability, -Extreme_new_log_probability,
				Extreme_new_log_probability > 0.0f ? 1.0f : -1.0f,
				0.2f, Ratio, Objective, Gradient, Approximate_kl)))
		{
			return false;
		}
		TestTrue(TEXT("The safely exponentiated extreme ratio is finite"), FMath::IsFinite(Ratio));
		TestTrue(TEXT("The extreme clipped objective is finite"), FMath::IsFinite(Objective));
		TestTrue(TEXT("The extreme clipped gradient is finite"), FMath::IsFinite(Gradient));
		TestTrue(TEXT("The extreme approximate KL remains visible and finite"), FMath::IsFinite(Approximate_kl));
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLPPOPolicyOutputGradientTest,
	"DeepRL.PPO.PolicyOutputGradient",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLPPOPolicyOutputGradientTest::RunTest(const FString& Parameters)
{
	const TArray<float> Mu = { 0.1f, -0.2f };
	const TArray<float> Raw_log_std = { -0.3f, 0.4f };
	const TArray<float> Pre_tanh_action = { 0.45f, -0.65f };
	const TArray<float> Action_low = { -2.0f, 10.0f };
	const TArray<float> Action_high = { 3.0f, 20.0f };
	constexpr float Objective_log_probability_gradient = 1.25f;
	constexpr float Entropy_coefficient = 0.07f;
	constexpr float Log_std_min = -2.0f;
	constexpr float Log_std_max = 2.0f;
	constexpr float H = 1.e-3f;

	TArray<float> Analytic_gradient;
	if (!TestTrue(TEXT("The analytic PPO output gradient succeeds"),
		UPPOAgent::Compute_policy_output_gradient(
			Mu, Raw_log_std, Pre_tanh_action,
			Objective_log_probability_gradient, Entropy_coefficient,
			Log_std_min, Log_std_max, Analytic_gradient)))
	{
		return false;
	}
	if (!TestEqual(TEXT("The actor gradient is ordered as Mu then RawLogStd"),
		Analytic_gradient.Num(), 4))
	{
		return false;
	}

	auto Evaluate_objective = [&](const TArray<float>& Candidate_mu,
		const TArray<float>& Candidate_raw_log_std, float& Out_objective)
	{
		float Log_probability = 0.0f;
		if (!UPPOAgent::Compute_action_log_probability(
			Candidate_mu, Candidate_raw_log_std, Pre_tanh_action,
			Action_low, Action_high, Log_std_min, Log_std_max, 1.e-6f, Log_probability))
		{
			return false;
		}
		Out_objective = Objective_log_probability_gradient * Log_probability;
		for (const float Raw_value : Candidate_raw_log_std)
		{
			// The pre-tanh Gaussian entropy has derivative +1 with respect to unclamped LogStd.
			Out_objective += Entropy_coefficient * FMath::Clamp(Raw_value, Log_std_min, Log_std_max);
		}
		return FMath::IsFinite(Out_objective);
	};

	for (int32 Index = 0; Index < Mu.Num(); ++Index)
	{
		TArray<float> Plus_mu = Mu;
		TArray<float> Minus_mu = Mu;
		Plus_mu[Index] += H;
		Minus_mu[Index] -= H;
		float Plus_objective = 0.0f;
		float Minus_objective = 0.0f;
		if (!Evaluate_objective(Plus_mu, Raw_log_std, Plus_objective)
			|| !Evaluate_objective(Minus_mu, Raw_log_std, Minus_objective))
		{
			AddError(TEXT("A finite-difference Mu objective could not be evaluated."));
			return false;
		}
		const float Numerical_gradient = (Plus_objective - Minus_objective) / (2.0f * H);
		TestEqual(TEXT("Analytic dJ/dMu matches central differences"),
			Analytic_gradient[Index], Numerical_gradient, 3.e-3f);
	}

	for (int32 Index = 0; Index < Raw_log_std.Num(); ++Index)
	{
		TArray<float> Plus_raw_log_std = Raw_log_std;
		TArray<float> Minus_raw_log_std = Raw_log_std;
		Plus_raw_log_std[Index] += H;
		Minus_raw_log_std[Index] -= H;
		float Plus_objective = 0.0f;
		float Minus_objective = 0.0f;
		if (!Evaluate_objective(Mu, Plus_raw_log_std, Plus_objective)
			|| !Evaluate_objective(Mu, Minus_raw_log_std, Minus_objective))
		{
			AddError(TEXT("A finite-difference RawLogStd objective could not be evaluated."));
			return false;
		}
		const float Numerical_gradient = (Plus_objective - Minus_objective) / (2.0f * H);
		TestEqual(TEXT("Analytic dJ/dRawLogStd matches central differences"),
			Analytic_gradient[Mu.Num() + Index], Numerical_gradient, 3.e-3f);
	}

	TArray<float> Saturated_gradient;
	if (!TestTrue(TEXT("The gradient helper accepts finite saturated RawLogStd values"),
		UPPOAgent::Compute_policy_output_gradient(
			Mu, { 3.0f, -3.0f }, Pre_tanh_action,
			Objective_log_probability_gradient, Entropy_coefficient,
			Log_std_min, Log_std_max, Saturated_gradient)))
	{
		return false;
	}
	TestEqual(TEXT("The upper RawLogStd clamp has zero derivative"), Saturated_gradient[2], 0.0f, 0.0f);
	TestEqual(TEXT("The lower RawLogStd clamp has zero derivative"), Saturated_gradient[3], 0.0f, 0.0f);

	UNeuralNetwork* Actor = NewObject<UNeuralNetwork>(GetTransientPackage());
	Actor->SetRandomSeed(7301);
	Actor->CreateNeuralNetwork(
		2, { 1, 4 }, { ENNActivationFunction::Linear },
		ENNOptimizer::SGD, ENNWeightInit::Uniform, ENNLossType::No_clipping, 1.0f);
	for (int32 Index = 0; Index < 4; ++Index)
	{
		Actor->SetMeanWeight(0, Index, 0, 0.0f);
		Actor->SetMeanBias(0, Index, Index < 2 ? Mu[Index] : Raw_log_std[Index - 2]);
	}
	const TArray<float> State = { 0.0f };
	float Objective_before = 0.0f;
	if (!Evaluate_objective(Mu, Raw_log_std, Objective_before))
	{
		return false;
	}
	Actor->TrainWithOutputGradientBatch({ State }, { Analytic_gradient }, 0.01f);
	const TArray<float> Output_after = Actor->Predict(State);
	if (!TestEqual(TEXT("The trained actor still emits four outputs"), Output_after.Num(), 4))
	{
		return false;
	}
	const TArray<float> Mu_after = { Output_after[0], Output_after[1] };
	const TArray<float> Raw_log_std_after = { Output_after[2], Output_after[3] };
	float Objective_after = 0.0f;
	if (!Evaluate_objective(Mu_after, Raw_log_std_after, Objective_after))
	{
		return false;
	}
	TestTrue(TEXT("Passing the positive objective gradient performs policy ascent"),
		Objective_after > Objective_before);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLPPOValueRegressionTest,
	"DeepRL.PPO.ValueRegression",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLPPOValueRegressionTest::RunTest(const FString& Parameters)
{
	UPPOAgent* Agent = NewObject<UPPOAgent>(GetTransientPackage());
	Agent->SetRandomSeed(7401);
	Agent->InitializeAgent(
		{ 1, 2 }, { 1, 1 },
		{ ENNActivationFunction::Linear }, { ENNActivationFunction::Linear },
		{ -1.0f }, { 1.0f }, ENNOptimizer::SGD,
		0.01f, 0.05f, 0.99f, 0.95f, 0.2f, 0.0f, 0.5f,
		4, 2, 1, -5.0f, 1.0f);
	if (!TestTrue(TEXT("The PPO value-regression agent initializes"), Agent->IsInitialized())
		|| !TestNotNull(TEXT("PPO owns a separate value network"), Agent->Get_value_network()))
	{
		return false;
	}

	UNeuralNetwork* Value_network = Agent->Get_value_network();
	Value_network->SetMeanWeight(0, 0, 0, 0.0f);
	Value_network->SetMeanBias(0, 0, 0.0f);
	const TArray<TArray<float>> Inputs = { { 0.5f }, { 0.5f }, { 0.5f }, { 0.5f } };
	const TArray<TArray<float>> Targets = { { 2.5f }, { 2.5f }, { 2.5f }, { 2.5f } };
	const TArray<float> Sample_weights = {
		Agent->Value_loss_coefficient, Agent->Value_loss_coefficient,
		Agent->Value_loss_coefficient, Agent->Value_loss_coefficient
	};
	const float Prediction_before = Value_network->Predict(Inputs[0])[0];
	for (int32 Step = 0; Step < 200; ++Step)
	{
		const TArray<float> Errors = Value_network->TrainRegressionBatch(
			Inputs, Targets, Sample_weights, 0.05f);
		if (Errors.Num() != Inputs.Num())
		{
			AddError(TEXT("Value regression did not return one error per sample."));
			return false;
		}
	}
	const float Prediction_after = Value_network->Predict(Inputs[0])[0];
	TestTrue(TEXT("The value prediction moves closer to the fixed return"),
		FMath::Abs(Prediction_after - 2.5f) < FMath::Abs(Prediction_before - 2.5f));
	TestEqual(TEXT("The PPO value network converges to the fixed return"),
		Prediction_after, 2.5f, 0.02f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLPPOOnPolicyRolloutLifecycleTest,
	"DeepRL.PPO.RolloutLifecycle",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLPPOOnPolicyRolloutLifecycleTest::RunTest(const FString& Parameters)
{
	UPPOAgent* Agent = NewObject<UPPOAgent>(GetTransientPackage());
	if (!TestTrue(TEXT("The rollout-lifecycle agent initializes"),
		DeepRLPPOTestHelpers::Initialize_one_dimensional_agent(Agent, 7501, 4, 2, 2)))
	{
		return false;
	}

	const TArray<float> State = { 0.25f };
	for (int32 Index = 0; Index < 3; ++Index)
	{
		TArray<float> Action;
		float Log_probability = 0.0f;
		float Value = 0.0f;
		if (!Agent->SelectAction(State, false, Action, Log_probability, Value)
			|| !Agent->StoreTransition(State, Action, 1.0f, true, Log_probability, Value))
		{
			return false;
		}
	}
	TestFalse(TEXT("A partial rollout is not ready to train"), Agent->IsReadyToTrain());
	TestFalse(TEXT("Training before RolloutSize is a normal gated no-op"), Agent->TrainAgent({}, true));
	TestEqual(TEXT("A gated training call preserves the partial rollout"), Agent->GetRolloutSize(), 3);

	TArray<float> Fourth_action;
	float Fourth_log_probability = 0.0f;
	float Fourth_value = 0.0f;
	if (!Agent->SelectAction(State, false, Fourth_action, Fourth_log_probability, Fourth_value)
		|| !Agent->StoreTransition(
			State, Fourth_action, 1.0f, true, Fourth_log_probability, Fourth_value))
	{
		return false;
	}
	TestTrue(TEXT("The configured rollout size opens the training gate"), Agent->IsReadyToTrain());
	if (!TestTrue(TEXT("A full valid rollout updates successfully"), Agent->TrainAgent({}, true)))
	{
		return false;
	}
	TestEqual(TEXT("A successful PPO update consumes the on-policy rollout"), Agent->GetRolloutSize(), 0);
	TestEqual(TEXT("A successful PPO update increments the counter"), Agent->GetUpdateCounter(), 1);

	for (int32 Index = 0; Index < 4; ++Index)
	{
		TArray<float> Action;
		float Log_probability = 0.0f;
		float Value = 0.0f;
		if (!Agent->SelectAction(State, false, Action, Log_probability, Value)
			|| !Agent->StoreTransition(State, Action, 0.5f, false, Log_probability, Value))
		{
			return false;
		}
	}
	AddExpectedError(TEXT("PPO TrainAgent:"), EAutomationExpectedErrorFlags::Contains, 1);
	TestFalse(TEXT("An invalid non-terminal bootstrap state rejects the update"),
		Agent->TrainAgent({ 0.0f, 1.0f }, false));
	TestEqual(TEXT("Failed update validation preserves the complete rollout"), Agent->GetRolloutSize(), 4);
	TestEqual(TEXT("Failed update validation does not advance the counter"), Agent->GetUpdateCounter(), 1);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLPPODeterministicEvaluationAndSeedingTest,
	"DeepRL.PPO.DeterministicEvaluationAndSeeding",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLPPODeterministicEvaluationAndSeedingTest::RunTest(const FString& Parameters)
{
	UPPOAgent* First_agent = NewObject<UPPOAgent>(GetTransientPackage());
	UPPOAgent* Second_agent = NewObject<UPPOAgent>(GetTransientPackage());
	if (!TestTrue(TEXT("The first seeded PPO agent initializes"),
		DeepRLPPOTestHelpers::Initialize_one_dimensional_agent(First_agent, 7601, 8, 4, 3))
		|| !TestTrue(TEXT("The second identically seeded PPO agent initializes"),
			DeepRLPPOTestHelpers::Initialize_one_dimensional_agent(Second_agent, 7601, 8, 4, 3)))
	{
		return false;
	}

	const TArray<float> State = { 0.375f };
	const TArray<float> First_actor_output = First_agent->Get_actor_network()->Predict(State);
	const TArray<float> Second_actor_output = Second_agent->Get_actor_network()->Predict(State);
	const TArray<float> First_value_output = First_agent->Get_value_network()->Predict(State);
	const TArray<float> Second_value_output = Second_agent->Get_value_network()->Predict(State);
	for (int32 Index = 0; Index < First_actor_output.Num(); ++Index)
	{
		TestEqual(TEXT("Equal seeds create identical actor parameters"),
			First_actor_output[Index], Second_actor_output[Index], 0.0f);
	}
	TestEqual(TEXT("Equal seeds create identical value parameters"),
		First_value_output[0], Second_value_output[0], 0.0f);

	TArray<float> Deterministic_action;
	float Deterministic_log_probability = 0.0f;
	float Deterministic_value = 0.0f;
	if (!First_agent->SelectAction(
		State, true, Deterministic_action, Deterministic_log_probability, Deterministic_value))
	{
		return false;
	}
	TArray<float> Expected_evaluation_action;
	if (!First_agent->Scale_action_to_environment(
		{ FMath::Tanh(First_actor_output[0]) }, Expected_evaluation_action))
	{
		return false;
	}
	TestEqual(TEXT("Deterministic selection uses physical tanh(Mu)"),
		Deterministic_action[0], Expected_evaluation_action[0], 0.0f);

	First_agent->SetEvaluationMode(true);
	TArray<float> Evaluation_action;
	float Evaluation_log_probability = 0.0f;
	float Evaluation_value = 0.0f;
	if (!First_agent->SelectAction(
		State, false, Evaluation_action, Evaluation_log_probability, Evaluation_value))
	{
		return false;
	}
	TestEqual(TEXT("Evaluation mode overrides a stochastic action request"),
		Evaluation_action[0], Expected_evaluation_action[0], 0.0f);
	First_agent->SetEvaluationMode(false);

	bool bTraining_samples_vary = false;
	float First_sampled_action = 0.0f;
	for (int32 Draw = 0; Draw < 8; ++Draw)
	{
		TArray<float> First_action;
		TArray<float> Second_action;
		float First_log_probability = 0.0f;
		float Second_log_probability = 0.0f;
		float First_value = 0.0f;
		float Second_value = 0.0f;
		if (!First_agent->SelectAction(State, false, First_action, First_log_probability, First_value)
			|| !Second_agent->SelectAction(State, false, Second_action, Second_log_probability, Second_value))
		{
			return false;
		}
		TestEqual(TEXT("Equal policy streams sample identical physical actions"),
			First_action[0], Second_action[0], 0.0f);
		TestEqual(TEXT("Equal policy streams sample identical log probabilities"),
			First_log_probability, Second_log_probability, 0.0f);
		TestEqual(TEXT("Identical value networks expose identical old values"),
			First_value, Second_value, 0.0f);
		if (Draw == 0)
		{
			First_sampled_action = First_action[0];
		}
		else
		{
			bTraining_samples_vary = bTraining_samples_vary
				|| FMath::Abs(First_action[0] - First_sampled_action) > 1.e-6f;
		}
		const float Reward = -FMath::Square(First_action[0] - 0.25f);
		if (!First_agent->StoreTransition(
				State, First_action, Reward, true, First_log_probability, First_value)
			|| !Second_agent->StoreTransition(
				State, Second_action, Reward, true, Second_log_probability, Second_value))
		{
			return false;
		}
	}
	TestTrue(TEXT("Training mode remains stochastic across successive selections"), bTraining_samples_vary);
	if (!TestTrue(TEXT("The first seeded PPO update succeeds"), First_agent->TrainAgent({}, true))
		|| !TestTrue(TEXT("The second seeded PPO update succeeds"), Second_agent->TrainAgent({}, true)))
	{
		return false;
	}

	const TArray<float> First_actor_after = First_agent->Get_actor_network()->Predict(State);
	const TArray<float> Second_actor_after = Second_agent->Get_actor_network()->Predict(State);
	for (int32 Index = 0; Index < First_actor_after.Num(); ++Index)
	{
		TestEqual(TEXT("Equal seeds and rollouts produce identical actor updates"),
			First_actor_after[Index], Second_actor_after[Index], 0.0f);
	}
	TestEqual(TEXT("Equal seeds and rollouts produce identical value updates"),
		First_agent->Get_value_network()->Predict(State)[0],
		Second_agent->Get_value_network()->Predict(State)[0], 0.0f);
	TestEqual(TEXT("Both seeded agents complete one update"), First_agent->GetUpdateCounter(), 1);
	TestEqual(TEXT("Both seeded agents retain matching update counters"),
		Second_agent->GetUpdateCounter(), First_agent->GetUpdateCounter());
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLPPOPhysicalActionRoundTripTest,
	"DeepRL.PPO.PhysicalActionRoundTrip",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLPPOPhysicalActionRoundTripTest::RunTest(const FString& Parameters)
{
	UPPOAgent* Agent = NewObject<UPPOAgent>(GetTransientPackage());
	Agent->SetRandomSeed(7701);
	Agent->InitializeAgent(
		{ 1, 8, 4 }, { 1, 8, 1 },
		{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
		{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
		{ -2.0f, 10.0f }, { 3.0f, 20.0f }, ENNOptimizer::Adam,
		0.001f, 0.001f, 0.99f, 0.95f, 0.2f, 0.0f, 0.5f,
		4, 2, 1, -5.0f, 1.0f);
	if (!TestTrue(TEXT("The two-dimensional scaling agent initializes"), Agent->IsInitialized()))
	{
		return false;
	}

	const TArray<float> Physical_action = { -1.0f, 17.5f };
	TArray<float> Normalized_action;
	TArray<float> Roundtrip_action;
	if (!TestTrue(TEXT("Physical action normalization succeeds"),
		Agent->Normalize_action_for_network(Physical_action, Normalized_action))
		|| !TestTrue(TEXT("Normalized action scaling succeeds"),
			Agent->Scale_action_to_environment(Normalized_action, Roundtrip_action)))
	{
		return false;
	}
	TestEqual(TEXT("Asymmetric action dimension 0 normalizes correctly"),
		Normalized_action[0], -0.6f, 1.e-6f);
	TestEqual(TEXT("Asymmetric action dimension 1 normalizes correctly"),
		Normalized_action[1], 0.5f, 1.e-6f);
	TestEqual(TEXT("Scale and normalization are inverse for dimension 0"),
		Roundtrip_action[0], Physical_action[0], 1.e-6f);
	TestEqual(TEXT("Scale and normalization are inverse for dimension 1"),
		Roundtrip_action[1], Physical_action[1], 1.e-6f);

	TArray<float> Normalized_low;
	TArray<float> Normalized_high;
	if (!Agent->Normalize_action_for_network({ -2.0f, 10.0f }, Normalized_low)
		|| !Agent->Normalize_action_for_network({ 3.0f, 20.0f }, Normalized_high))
	{
		return false;
	}
	for (int32 Index = 0; Index < 2; ++Index)
	{
		TestEqual(TEXT("Every physical lower bound maps to -1"), Normalized_low[Index], -1.0f, 0.0f);
		TestEqual(TEXT("Every physical upper bound maps to +1"), Normalized_high[Index], 1.0f, 0.0f);
	}

	const TArray<float> Edge_action = { -2.0f, 20.0f };
	if (!TestTrue(TEXT("A physical action on exact bounds can be stored safely"),
		Agent->StoreTransition({ 0.0f }, Edge_action, 0.0f, true, 0.0f, 0.0f)))
	{
		return false;
	}
	if (!TestEqual(TEXT("The edge transition is present in the rollout"), Agent->GetRolloutSize(), 1))
	{
		return false;
	}
	TestTrue(TEXT("Clamping before atanh keeps reconstructed pre-tanh actions finite"),
		DeepRLPPOTestHelpers::Is_finite_array(DeepRLPPOTestHelpers::Rollout_transition(*Agent, 0).Pre_tanh_action));

	UPPOAgent* Tiny_range_agent = NewObject<UPPOAgent>(GetTransientPackage());
	Tiny_range_agent->InitializeAgent(
		{ 1, 2 }, { 1, 1 },
		{ ENNActivationFunction::Linear }, { ENNActivationFunction::Linear },
		{ 0.0f }, { 1.e-8f }, ENNOptimizer::Adam,
		0.001f, 0.001f, 0.99f, 0.95f, 0.2f, 0.0f, 0.5f,
		2, 1, 1, -5.0f, 1.0f);
	if (!TestTrue(TEXT("A representable sub-micro physical range initializes"),
		Tiny_range_agent->IsInitialized()))
	{
		return false;
	}
	TArray<float> Rejected_normalized;
	TestFalse(TEXT("ULP-scaled validation rejects an action far outside a tiny range"),
		Tiny_range_agent->Normalize_action_for_network({ 5.e-7f }, Rejected_normalized));

	const TArray<float> Prediction_before_rejected_transition =
		Tiny_range_agent->Get_actor_network()->Predict({ 0.0f });
	AddExpectedError(TEXT("PPO StoreTransition:"), EAutomationExpectedErrorFlags::Contains, 1);
	TestFalse(TEXT("Extreme training data is rejected before any network update"),
		Tiny_range_agent->StoreTransition(
			{ 1.e20f }, { 0.0f }, 1.e20f, true, 0.0f, 0.0f));
	TestEqual(TEXT("Rejected extreme data does not enter the rollout"),
		Tiny_range_agent->GetRolloutSize(), 0);
	TestTrue(TEXT("Rejected extreme data leaves actor parameters unchanged"),
		Tiny_range_agent->Get_actor_network()->Predict({ 0.0f })
			== Prediction_before_rejected_transition);

	const float Large_offset_low = 1.e10f;
	float Large_offset_high = Large_offset_low;
	for (int32 Step = 0; Step < 4; ++Step)
	{
		Large_offset_high = std::nextafter(
			Large_offset_high, std::numeric_limits<float>::max());
	}
	const float Large_offset_outside = std::nextafter(
		Large_offset_high, std::numeric_limits<float>::max());
	UPPOAgent* Large_offset_agent = NewObject<UPPOAgent>(GetTransientPackage());
	Large_offset_agent->InitializeAgent(
		{ 1, 2 }, { 1, 1 },
		{ ENNActivationFunction::Linear }, { ENNActivationFunction::Linear },
		{ Large_offset_low }, { Large_offset_high }, ENNOptimizer::Adam,
		0.001f, 0.001f, 0.99f, 0.95f, 0.2f, 0.0f, 0.5f,
		2, 1, 1, -5.0f, 1.0f);
	if (!TestTrue(TEXT("A large-offset range with a representable midpoint initializes"),
		Large_offset_agent->IsInitialized()))
	{
		return false;
	}
	TestFalse(TEXT("ULP validation rejects the next float above a narrow large-offset range"),
		Large_offset_agent->Normalize_action_for_network(
			{ Large_offset_outside }, Rejected_normalized));

	AddExpectedError(TEXT("PPO InitializeAgent:"), EAutomationExpectedErrorFlags::Contains, 2);
	UPPOAgent* Adjacent_bounds_agent = NewObject<UPPOAgent>(GetTransientPackage());
	Adjacent_bounds_agent->InitializeAgent(
		{ 1, 2 }, { 1, 1 },
		{ ENNActivationFunction::Linear }, { ENNActivationFunction::Linear },
		{ 1.0f }, { 1.0f + std::numeric_limits<float>::epsilon() }, ENNOptimizer::Adam,
		0.001f, 0.001f, 0.99f, 0.95f, 0.2f, 0.0f, 0.5f,
		2, 1, 1, -5.0f, 1.0f);
	TestFalse(TEXT("Bounds without a representable interior point are rejected"),
		Adjacent_bounds_agent->IsInitialized());

	UPPOAgent* Extreme_learning_rate_agent = NewObject<UPPOAgent>(GetTransientPackage());
	Extreme_learning_rate_agent->InitializeAgent(
		{ 1, 2 }, { 1, 1 },
		{ ENNActivationFunction::Linear }, { ENNActivationFunction::Linear },
		{ -1.0f }, { 1.0f }, ENNOptimizer::SGD,
		std::numeric_limits<float>::max(), 0.001f,
		0.99f, 0.95f, 0.2f, 0.0f, 0.5f,
		2, 1, 1, -5.0f, 1.0f);
	TestFalse(TEXT("An extreme finite learning rate is rejected before allocation"),
		Extreme_learning_rate_agent->IsInitialized());
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLPPOAgentSaveLoadRoundTripTest,
	"DeepRL.PPO.SaveLoadRoundTrip",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLPPOAgentSaveLoadRoundTripTest::RunTest(const FString& Parameters)
{
	UPPOAgent* Source = NewObject<UPPOAgent>(GetTransientPackage());
	Source->SetRandomSeed(7801);
	Source->InitializeAgent(
		{ 1, 8, 2 }, { 1, 8, 1 },
		{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
		{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
		{ -2.0f }, { 3.0f }, ENNOptimizer::Adam,
		0.0013f, 0.0021f, 0.93f, 0.87f, 0.17f, 0.013f, 0.65f,
		4, 2, 3, -4.5f, 0.8f);
	if (!TestTrue(TEXT("The source PPO agent initializes"), Source->IsInitialized()))
	{
		return false;
	}

	const TArray<float> State = { 0.4f };
	if (!DeepRLPPOTestHelpers::Collect_terminal_bandit_rollout(Source, State, 0.6f)
		|| !TestTrue(TEXT("The source completes an update before saving"), Source->TrainAgent({}, true)))
	{
		return false;
	}
	for (int32 Index = 0; Index < 2; ++Index)
	{
		TArray<float> Action;
		float Log_probability = 0.0f;
		float Value = 0.0f;
		if (!Source->SelectAction(State, false, Action, Log_probability, Value)
			|| !Source->StoreTransition(
				State, Action, -FMath::Square(Action[0] - 0.6f), true, Log_probability, Value))
		{
			return false;
		}
	}
	Source->SetEvaluationMode(true);

	const TArray<float> Actor_prediction = Source->Get_actor_network()->Predict(State);
	const float Value_prediction = Source->Get_value_network()->Predict(State)[0];
	const float Saved_approximate_kl = Source->GetLastApproximateKL();
	const float Saved_policy_objective = Source->Last_policy_objective;
	const FPPOTransition Saved_transition = DeepRLPPOTestHelpers::Rollout_transition(*Source, 0);
	const FString Relative_path = TEXT("Tests/PPO_Roundtrip.agent");
	const FString Base_path = FPaths::ConvertRelativePathToFull(
		FPaths::ProjectSavedDir() / TEXT("Models") / Relative_path);
	for (const TCHAR* Suffix : {
		TEXT(".ppo.actor"), TEXT(".ppo.value"), TEXT(".ppo"),
		TEXT(".ppo.actor.tmp"), TEXT(".ppo.value.tmp"), TEXT(".ppo.tmp"),
		TEXT(".ppo.actor.bak"), TEXT(".ppo.value.bak"), TEXT(".ppo.bak"),
		TEXT(".ppo.actor.bak.tmp"), TEXT(".ppo.value.bak.tmp"), TEXT(".ppo.bak.tmp") })
	{
		IFileManager::Get().Delete(*(Base_path + Suffix), false, true, true);
	}
	if (!TestTrue(TEXT("Saving a PPO agent with an in-progress rollout succeeds"),
		Source->SaveAgent(Relative_path)))
	{
		return false;
	}

	UPPOAgent* Loaded = NewObject<UPPOAgent>(GetTransientPackage());
	const bool bLoaded = Loaded->LoadAgent(Relative_path);
	if (!TestTrue(TEXT("Loading PPO into an uninitialized object succeeds"), bLoaded))
	{
		return false;
	}

	const TArray<float> Loaded_actor_prediction = Loaded->Get_actor_network()->Predict(State);
	for (int32 Index = 0; Index < Actor_prediction.Num(); ++Index)
	{
		TestEqual(TEXT("Actor prediction and optimizer-backed parameters roundtrip exactly"),
			Loaded_actor_prediction[Index], Actor_prediction[Index], 0.0f);
	}
	TestEqual(TEXT("Value prediction roundtrips exactly"),
		Loaded->Get_value_network()->Predict(State)[0], Value_prediction, 0.0f);
	TestEqual(TEXT("Action lower bound roundtrips"), Loaded->Action_low[0], -2.0f, 0.0f);
	TestEqual(TEXT("Action upper bound roundtrips"), Loaded->Action_high[0], 3.0f, 0.0f);
	TestEqual(TEXT("Actor learning rate roundtrips"), Loaded->Actor_learning_rate, 0.0013f, 0.0f);
	TestEqual(TEXT("Value learning rate roundtrips"), Loaded->Value_learning_rate, 0.0021f, 0.0f);
	TestEqual(TEXT("Gamma roundtrips"), Loaded->Gamma, 0.93f, 0.0f);
	TestEqual(TEXT("GAE lambda roundtrips"), Loaded->Gae_lambda, 0.87f, 0.0f);
	TestEqual(TEXT("Clip epsilon roundtrips"), Loaded->Clip_epsilon, 0.17f, 0.0f);
	TestEqual(TEXT("Entropy coefficient roundtrips"), Loaded->Entropy_coefficient, 0.013f, 0.0f);
	TestEqual(TEXT("Value loss coefficient roundtrips"), Loaded->Value_loss_coefficient, 0.65f, 0.0f);
	TestEqual(TEXT("Rollout capacity roundtrips"), Loaded->Rollout_capacity, 4);
	TestEqual(TEXT("Minibatch size roundtrips"), Loaded->Minibatch_size, 2);
	TestEqual(TEXT("Update epochs roundtrip"), Loaded->Update_epochs, 3);
	TestEqual(TEXT("Minimum LogStd roundtrips"), Loaded->Log_std_min, -4.5f, 0.0f);
	TestEqual(TEXT("Maximum LogStd roundtrips"), Loaded->Log_std_max, 0.8f, 0.0f);
	TestEqual(TEXT("Random seed roundtrips"), Loaded->GetRandomSeed(), 7801);
	TestTrue(TEXT("Seeded-random mode roundtrips"), Loaded->IsRandomSeeded());
	TestEqual(TEXT("Update counter roundtrips"), Loaded->GetUpdateCounter(), 1);
	TestEqual(TEXT("Approximate KL metric roundtrips"),
		Loaded->GetLastApproximateKL(), Saved_approximate_kl, 0.0f);
	TestEqual(TEXT("Policy objective metric roundtrips"),
		Loaded->Last_policy_objective, Saved_policy_objective, 0.0f);
	TestTrue(TEXT("Evaluation mode roundtrips"), Loaded->bEvaluation_mode);
	if (!TestEqual(TEXT("The in-progress rollout size roundtrips"), Loaded->GetRolloutSize(), 2))
	{
		return false;
	}
	const FPPOTransition Loaded_transition = DeepRLPPOTestHelpers::Rollout_transition(*Loaded, 0);
	TestEqual(TEXT("Rollout reward roundtrips"), Loaded_transition.Reward, Saved_transition.Reward, 0.0f);
	TestEqual(TEXT("Rollout old log probability roundtrips"),
		Loaded_transition.Old_log_probability, Saved_transition.Old_log_probability, 0.0f);
	TestEqual(TEXT("Rollout old value roundtrips"),
		Loaded_transition.Old_value, Saved_transition.Old_value, 0.0f);
	TestEqual(TEXT("Rollout normalized action roundtrips"),
		Loaded_transition.Normalized_action[0], Saved_transition.Normalized_action[0], 0.0f);
	TestEqual(TEXT("Rollout pre-tanh action roundtrips"),
		Loaded_transition.Pre_tanh_action[0], Saved_transition.Pre_tanh_action[0], 0.0f);

	const TArray<float> Prediction_before_corruption = Loaded->Get_actor_network()->Predict(State);
	const int32 Counter_before_corruption = Loaded->GetUpdateCounter();
	const int32 Rollout_before_corruption = Loaded->GetRolloutSize();
	TArray<uint8> Corrupted_sidecar;
	const FString Sidecar_path = Base_path + TEXT(".ppo");
	if (!TestTrue(TEXT("The versioned PPO sidecar can be read for the corruption fixture"),
		FFileHelper::LoadFileToArray(Corrupted_sidecar, *Sidecar_path))
		|| !TestTrue(TEXT("The PPO sidecar contains a payload and checksum"),
			Corrupted_sidecar.Num() > 16))
	{
		return false;
	}
	const TArray<uint8> Clean_sidecar = Corrupted_sidecar;
	Corrupted_sidecar[Corrupted_sidecar.Num() / 2] ^= 0x01;
	if (!TestTrue(TEXT("The deliberately corrupted PPO sidecar is written"),
		FFileHelper::SaveArrayToFile(Corrupted_sidecar, *Sidecar_path)))
	{
		return false;
	}
	for (const TPair<const TCHAR*, const TCHAR*>& Backup_pair : {
		TPair<const TCHAR*, const TCHAR*>(TEXT(".ppo.actor"), TEXT(".ppo.actor.bak")),
		TPair<const TCHAR*, const TCHAR*>(TEXT(".ppo.value"), TEXT(".ppo.value.bak")) })
	{
		if (!TestEqual(TEXT("A complete backup checkpoint fixture is copied"),
			IFileManager::Get().Copy(
				*(Base_path + Backup_pair.Value), *(Base_path + Backup_pair.Key), true, true),
			static_cast<uint32>(COPY_OK)))
		{
			return false;
		}
	}
	if (!TestTrue(TEXT("The clean backup sidecar fixture is written"),
		FFileHelper::SaveArrayToFile(Clean_sidecar, *(Base_path + TEXT(".ppo.bak")))))
	{
		return false;
	}
	UPPOAgent* Recovered = NewObject<UPPOAgent>(GetTransientPackage());
	if (!TestTrue(TEXT("LoadAgent recovers a complete backup after canonical corruption"),
		Recovered->LoadAgent(Relative_path)))
	{
		return false;
	}
	TestTrue(TEXT("Backup recovery restores the expected actor parameters"),
		Recovered->Get_actor_network()->Predict(State) == Prediction_before_corruption);
	for (const TCHAR* Backup_suffix : {
		TEXT(".ppo.actor.bak"), TEXT(".ppo.value.bak"), TEXT(".ppo.bak") })
	{
		IFileManager::Get().Delete(*(Base_path + Backup_suffix), false, true, true);
	}
	AddExpectedError(TEXT("PPO LoadAgent:"), EAutomationExpectedErrorFlags::Contains, 1);
	TestFalse(TEXT("The sidecar CRC rejects a finite-looking single-byte corruption"),
		Loaded->LoadAgent(Relative_path));
	TestTrue(TEXT("A failed transactional load preserves actor parameters"),
		Loaded->Get_actor_network()->Predict(State) == Prediction_before_corruption);
	TestEqual(TEXT("A failed transactional load preserves the update counter"),
		Loaded->GetUpdateCounter(), Counter_before_corruption);
	TestEqual(TEXT("A failed transactional load preserves the in-progress rollout"),
		Loaded->GetRolloutSize(), Rollout_before_corruption);
	for (const TCHAR* Suffix : {
		TEXT(".ppo.actor"), TEXT(".ppo.value"), TEXT(".ppo"),
		TEXT(".ppo.actor.tmp"), TEXT(".ppo.value.tmp"), TEXT(".ppo.tmp"),
		TEXT(".ppo.actor.bak"), TEXT(".ppo.value.bak"), TEXT(".ppo.bak"),
		TEXT(".ppo.actor.bak.tmp"), TEXT(".ppo.value.bak.tmp"), TEXT(".ppo.bak.tmp") })
	{
		IFileManager::Get().Delete(*(Base_path + Suffix), false, true, true);
	}

	Source->SetEvaluationMode(false);
	Loaded->SetEvaluationMode(false);
	for (int32 Index = 0; Index < 2; ++Index)
	{
		TArray<float> Source_action;
		TArray<float> Loaded_action;
		float Source_log_probability = 0.0f;
		float Loaded_log_probability = 0.0f;
		float Source_value = 0.0f;
		float Loaded_value = 0.0f;
		if (!Source->SelectAction(State, false, Source_action, Source_log_probability, Source_value)
			|| !Loaded->SelectAction(State, false, Loaded_action, Loaded_log_probability, Loaded_value))
		{
			return false;
		}
		TestEqual(TEXT("The restored policy stream resumes at the same sample"),
			Loaded_action[0], Source_action[0], 0.0f);
		TestEqual(TEXT("The resumed sample has the same log probability"),
			Loaded_log_probability, Source_log_probability, 0.0f);
		const float Reward = -FMath::Square(Source_action[0] - 0.6f);
		if (!Source->StoreTransition(
				State, Source_action, Reward, true, Source_log_probability, Source_value)
			|| !Loaded->StoreTransition(
				State, Loaded_action, Reward, true, Loaded_log_probability, Loaded_value))
		{
			return false;
		}
	}
	if (!TestTrue(TEXT("The source continues training after save"), Source->TrainAgent({}, true))
		|| !TestTrue(TEXT("The loaded agent continues training"), Loaded->TrainAgent({}, true)))
	{
		return false;
	}
	const TArray<float> Continued_source_actor = Source->Get_actor_network()->Predict(State);
	const TArray<float> Continued_loaded_actor = Loaded->Get_actor_network()->Predict(State);
	for (int32 Index = 0; Index < Continued_source_actor.Num(); ++Index)
	{
		TestEqual(TEXT("Restored optimizer and shuffle state produce the same continued actor update"),
			Continued_loaded_actor[Index], Continued_source_actor[Index], 0.0f);
	}
	TestEqual(TEXT("Restored optimizer state produces the same continued value update"),
		Loaded->Get_value_network()->Predict(State)[0],
		Source->Get_value_network()->Predict(State)[0], 0.0f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLPPOContinuousBanditConvergenceTest,
	"DeepRL.PPO.ContinuousBanditConvergence",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLPPOContinuousBanditConvergenceTest::RunTest(const FString& Parameters)
{
	UPPOAgent* Agent = NewObject<UPPOAgent>(GetTransientPackage());
	Agent->SetRandomSeed(7901);
	Agent->InitializeAgent(
		{ 1, 2 }, { 1, 1 },
		{ ENNActivationFunction::Linear }, { ENNActivationFunction::Linear },
		{ -1.0f }, { 1.0f }, ENNOptimizer::Adam,
		0.003f, 0.01f, 0.99f, 0.95f, 0.2f, 0.0f, 0.5f,
		64, 32, 6, -2.0f, 1.0f);
	if (!TestTrue(TEXT("The continuous-bandit PPO agent initializes"), Agent->IsInitialized()))
	{
		return false;
	}

	UNeuralNetwork* Actor = Agent->Get_actor_network();
	UNeuralNetwork* Value_network = Agent->Get_value_network();
	Actor->SetMeanWeight(0, 0, 0, 0.0f);
	Actor->SetMeanBias(0, 0, -0.7f);
	Actor->SetMeanWeight(0, 1, 0, 0.0f);
	Actor->SetMeanBias(0, 1, -0.35f);
	Value_network->SetMeanWeight(0, 0, 0, 0.0f);
	Value_network->SetMeanBias(0, 0, 0.0f);

	const TArray<float> State = { 1.0f };
	constexpr float Optimal_action = 0.35f;
	TArray<float> Initial_action;
	float Initial_log_probability = 0.0f;
	float Initial_value = 0.0f;
	if (!Agent->SelectAction(State, true, Initial_action, Initial_log_probability, Initial_value))
	{
		return false;
	}
	const float Initial_error = FMath::Abs(Initial_action[0] - Optimal_action);

	for (int32 Update = 0; Update < 100; ++Update)
	{
		if (!DeepRLPPOTestHelpers::Collect_terminal_bandit_rollout(Agent, State, Optimal_action))
		{
			AddError(TEXT("PPO could not collect a complete on-policy bandit rollout."));
			return false;
		}
		if (!Agent->TrainAgent({}, true))
		{
			AddError(TEXT("PPO TrainAgent unexpectedly failed during bandit convergence."));
			return false;
		}
	}

	Agent->SetEvaluationMode(true);
	TArray<float> Learned_action;
	float Learned_log_probability = 0.0f;
	float Learned_value = 0.0f;
	if (!Agent->SelectAction(State, false, Learned_action, Learned_log_probability, Learned_value)
		|| !TestEqual(TEXT("The learned policy emits one bounded action"), Learned_action.Num(), 1))
	{
		return false;
	}
	const float Final_error = FMath::Abs(Learned_action[0] - Optimal_action);
	TestTrue(TEXT("The deterministic policy mean moves substantially toward the optimum"),
		Learned_action[0] > Initial_action[0] + 0.5f);
	TestTrue(TEXT("PPO reduces the quadratic-bandit action error by at least 0.5"),
		Final_error < Initial_error - 0.5f);
	TestEqual(TEXT("PPO converges near the bounded continuous optimum"),
		Learned_action[0], Optimal_action, 0.15f);
	TestTrue(TEXT("The converged action and reported statistics remain finite"),
		FMath::IsFinite(Learned_action[0])
		&& FMath::IsFinite(Learned_log_probability)
		&& FMath::IsFinite(Learned_value)
		&& FMath::IsFinite(Agent->GetLastApproximateKL()));
	return true;
}


// --- PPO rollout on the experience store --------------------------------------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLPPORolloutStoreLayoutTest,
	"DeepRL.PPO.RolloutLivesInAnOrderedStore",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLPPORolloutStoreLayoutTest::RunTest(const FString& Parameters)
{
	UPPOAgent* Agent = NewObject<UPPOAgent>(GetTransientPackage());
	if (!DeepRLPPOTestHelpers::Initialize_one_dimensional_agent(Agent, 4, /*rollout*/ 6, 3, 2))
	{
		return false;
	}
	const FRLExperienceStore& Store = Agent->Get_rollout_store();
	const FRLExperienceLayout& Layout = Store.GetLayout();
	TestEqual(TEXT("The rollout capacity is the store capacity"), Layout.Capacity, 6);
	TestFalse(TEXT("A rollout never needs a successor observation"), Layout.bTracksNextObservation);
	TestTrue(TEXT("Extra channels: pre-tanh action, old log probability, old value, advantage, return"),
		Layout.ExtraChannelSizes == TArray<int32>({ 1, 1, 1, 1, 1 }));

	// Three terminal steps with distinct values, then read them back through the accessor.
	const TArray<float> State = { 0.25f };
	TArray<float> Selected_log_probability, Selected_value;
	for (int32 Step = 0; Step < 3; ++Step)
	{
		TArray<float> Action;
		float Log_probability = 0.0f;
		float Value = 0.0f;
		if (!Agent->SelectAction(State, false, Action, Log_probability, Value)
			|| !Agent->StoreTransition(State, Action, float(Step) + 0.5f, Step == 1, Log_probability, Value))
		{
			return false;
		}
		Selected_log_probability.Add(Log_probability);
		Selected_value.Add(Value);
	}
	TestEqual(TEXT("Three transitions are collected"), Agent->GetRolloutSize(), 3);
	for (int32 Step = 0; Step < 3; ++Step)
	{
		FPPOTransition Transition;
		if (!TestTrue(TEXT("A transition can be read back"), Agent->Get_rollout_transition(Step, Transition)))
		{
			return false;
		}
		TestEqual(TEXT("Reward"), Transition.Reward, float(Step) + 0.5f, 0.0f);
		TestEqual(TEXT("Done flag"), Transition.bIs_done, Step == 1);
		TestEqual(TEXT("Old log probability"), Transition.Old_log_probability, Selected_log_probability[Step], 0.0f);
		TestEqual(TEXT("Old value"), Transition.Old_value, Selected_value[Step], 0.0f);
		TestEqual(TEXT("Advantage is zero before training"), Transition.Advantage, 0.0f, 0.0f);
		TestEqual(TEXT("Return is zero before training"), Transition.Return, 0.0f, 0.0f);
		TestEqual(TEXT("The state is stored"), Transition.State[0], 0.25f, 0.0f);
	}
	FPPOTransition Missing;
	TestFalse(TEXT("An index outside the rollout is refused"), Agent->Get_rollout_transition(3, Missing));

	// Filling the rollout, training and clearing: GAE writes the advantage and return channels, then the rollout is consumed.
	while (!Agent->IsReadyToTrain())
	{
		TArray<float> Action;
		float Log_probability = 0.0f;
		float Value = 0.0f;
		if (!Agent->SelectAction(State, false, Action, Log_probability, Value)
			|| !Agent->StoreTransition(State, Action, 1.0f, true, Log_probability, Value))
		{
			return false;
		}
	}
	TestEqual(TEXT("A full rollout holds exactly its capacity"), Agent->GetRolloutSize(), 6);
	TestTrue(TEXT("Training consumes the rollout"), Agent->TrainAgent(TArray<float>(), true));
	TestEqual(TEXT("The store is empty after an update"), Agent->GetRolloutSize(), 0);
	TestFalse(TEXT("Not ready after an update"), Agent->IsReadyToTrain());
	Agent->ClearRollout();
	TestEqual(TEXT("ClearRollout keeps it empty"), Agent->GetRolloutSize(), 0);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLPPOLegacySidecarTest,
	"DeepRL.PPO.LegacySidecarRolloutIgnored",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLPPOLegacySidecarTest::RunTest(const FString& Parameters)
{
	const FString Relative_path = TEXT("Tests/PPOLegacy/") + FGuid::NewGuid().ToString(EGuidFormats::Digits) + TEXT("/Agent");
	const FString Base_path = FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() / TEXT("Models") / Relative_path);
	const TArray<float> State = { 0.5f };

	UPPOAgent* Source = NewObject<UPPOAgent>(GetTransientPackage());
	if (!DeepRLPPOTestHelpers::Initialize_one_dimensional_agent(Source, 8, /*rollout*/ 6, 3, 2))
	{
		return false;
	}
	for (int32 Step = 0; Step < 4; ++Step)
	{
		TArray<float> Action;
		float Log_probability = 0.0f;
		float Value = 0.0f;
		if (!Source->SelectAction(State, false, Action, Log_probability, Value)
			|| !Source->StoreTransition(State, Action, 1.0f, Step == 3, Log_probability, Value))
		{
			return false;
		}
	}
	if (!TestTrue(TEXT("The agent saves"), Source->SaveAgent(Relative_path)))
	{
		return false;
	}

	// Version 3: the in-progress rollout is restored.
	UPPOAgent* Loaded = NewObject<UPPOAgent>(GetTransientPackage());
	if (!TestTrue(TEXT("A version 3 sidecar loads"), Loaded->LoadAgent(Relative_path)))
	{
		return false;
	}
	TestEqual(TEXT("The collected rollout is restored"), Loaded->GetRolloutSize(), 4);
	TArray<uint8> SourceBytes, LoadedBytes;
	FString Error;
	Source->Get_rollout_store().SerializeToBytes(SourceBytes, Error);
	Loaded->Get_rollout_store().SerializeToBytes(LoadedBytes, Error);
	TestTrue(TEXT("The restored rollout is identical"), SourceBytes == LoadedBytes);

	// Version 2 (legacy): crafted from the version 3 file. The rollout is not read; the file checksum still is.
	TArray<uint8> VersionThree;
	const FString Sidecar_path = Base_path + TEXT(".ppo");
	if (!TestTrue(TEXT("The sidecar is readable"), FFileHelper::LoadFileToArray(VersionThree, *Sidecar_path)))
	{
		return false;
	}
	const int32 Header_end = VersionThree.Num() - 4 /* CRC */ - 4 /* blob size */ - SourceBytes.Num();
	TArray<uint8> Legacy;
	Legacy.Append(VersionThree.GetData(), Header_end);
	const int32 Two = 2;
	FMemory::Memcpy(Legacy.GetData() + 4, &Two, sizeof(int32));
	const int32 Transition_count = 4;
	Legacy.Append(reinterpret_cast<const uint8*>(&Transition_count), sizeof(int32));
	for (int32 I = 0; I < 96; ++I)
	{
		Legacy.Add(static_cast<uint8>(I * 7 + 3)); // stands in for the old records
	}
	const uint32 Crc = FCrc::MemCrc32(Legacy.GetData(), Legacy.Num());
	Legacy.Append(reinterpret_cast<const uint8*>(&Crc), sizeof(uint32));
	if (!TestTrue(TEXT("The legacy sidecar is written"), FFileHelper::SaveArrayToFile(Legacy, *Sidecar_path)))
	{
		return false;
	}
	UPPOAgent* Lenient = NewObject<UPPOAgent>(GetTransientPackage());
	DeepRLPPOCaptureHelpers::FRLCaptureDevice Capture;
	GLog->AddOutputDevice(&Capture);
	const bool bLoaded = Lenient->LoadAgent(Relative_path);
	GLog->FlushThreadedLogs();
	GLog->RemoveOutputDevice(&Capture);
	TestTrue(TEXT("A legacy sidecar loads"), bLoaded);
	TestEqual(TEXT("The rollout restarts empty"), Lenient->GetRolloutSize(), 0);
	TestTrue(TEXT("The legacy-rollout warning is written"), Capture.Contains(TEXT("Warning: ")) && Capture.Contains(TEXT("Legacy rollout")));
	TestEqual(TEXT("The networks load"), Lenient->Get_actor_network()->Predict(State), Source->Get_actor_network()->Predict(State));
	TestTrue(TEXT("The agent collects a fresh rollout afterwards"), Lenient->IsInitialized() && Lenient->Get_rollout_store().IsInitialized());

	// A legacy file with a wrong checksum is refused, and so is a damaged version 3 container.
	AddExpectedError(TEXT("PPO LoadAgent:"), EAutomationExpectedErrorFlags::Contains, 2);
	TArray<uint8> Bad_legacy = Legacy;
	Bad_legacy[Header_end + 10] ^= 1;
	FFileHelper::SaveArrayToFile(Bad_legacy, *Sidecar_path);
	TestFalse(TEXT("A legacy sidecar with a wrong checksum is refused"), NewObject<UPPOAgent>(GetTransientPackage())->LoadAgent(Relative_path));
	TArray<uint8> Bad_container = VersionThree;
	Bad_container[Bad_container.Num() - 40] ^= 0x10;
	const uint32 Fixed_crc = FCrc::MemCrc32(Bad_container.GetData(), Bad_container.Num() - 4);
	FMemory::Memcpy(Bad_container.GetData() + Bad_container.Num() - 4, &Fixed_crc, sizeof(uint32));
	FFileHelper::SaveArrayToFile(Bad_container, *Sidecar_path);
	TestFalse(TEXT("A damaged container behind a valid file checksum is refused"), NewObject<UPPOAgent>(GetTransientPackage())->LoadAgent(Relative_path));
	return true;
}


IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLPPOStoredValuesDriveAdvantagesTest,
	"DeepRL.PPO.TrainingUsesStoredValuesForAdvantages",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLPPOStoredValuesDriveAdvantagesTest::RunTest(const FString& Parameters)
{
	// Two terminal steps with the same state and zero reward: the advantage of a step is -Old_value, so the action
	// taken with the lower stored value must be reinforced. Reading the wrong channel would give both steps the
	// same advantage (zero after normalization) and leave the policy where it was.
	UPPOAgent* Agent = NewObject<UPPOAgent>(GetTransientPackage());
	if (!DeepRLPPOTestHelpers::Initialize_one_dimensional_agent(Agent, 12, /*rollout*/ 2, 2, 4, ENNOptimizer::Adam, 0.02f, 0.001f))
	{
		return false;
	}
	const TArray<float> State = { 0.4f };
	const auto Greedy_action = [&]()
	{
		Agent->SetEvaluationMode(true);
		TArray<float> Action;
		float Log_probability = 0.0f;
		float Value = 0.0f;
		Agent->SelectAction(State, true, Action, Log_probability, Value);
		Agent->SetEvaluationMode(false);
		return Action.Num() == 1 ? Action[0] : 1.e9f;
	};
	const float Before = Greedy_action();

	// Old log probabilities that match the current policy, so the first ratio is one.
	const TArray<float> Output = Agent->Get_actor_network()->Predict(State);
	const auto Log_probability_of = [&](float Action)
	{
		float Log_probability = 0.0f;
		UPPOAgent::Compute_action_log_probability({ Output[0] }, { Output[1] }, { std::atanh(Action) }, Agent->Action_low,
			Agent->Action_high, Agent->Log_std_min, Agent->Log_std_max, 1.e-6f, Log_probability);
		return Log_probability;
	};
	const float Reinforced_action = -0.5f;
	const float Penalized_action = 0.5f;
	if (!TestTrue(TEXT("The first step is stored"),
			Agent->StoreTransition(State, { Reinforced_action }, 0.0f, true, Log_probability_of(Reinforced_action), /*Old_value*/ -1.0f))
		|| !TestTrue(TEXT("The second step is stored"),
			Agent->StoreTransition(State, { Penalized_action }, 0.0f, true, Log_probability_of(Penalized_action), /*Old_value*/ 1.0f)))
	{
		return false;
	}
	if (!TestTrue(TEXT("The update runs"), Agent->TrainAgent(TArray<float>(), true)))
	{
		return false;
	}
	const float After = Greedy_action();
	TestTrue(*FString::Printf(TEXT("The policy moved toward the reinforced action (%g -> %g)"), Before, After), After < Before - 0.005f);
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
