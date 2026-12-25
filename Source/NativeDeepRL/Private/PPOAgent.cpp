// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "PPOAgent.h"
#include "NativeDeepRL.h"
#include "IO/RLPathPolicy.h"

#include "HAL/FileManager.h"
#include "Misc/Crc.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/BufferArchive.h"
#include "Serialization/MemoryReader.h"

#include <cmath>
#include <limits>

namespace
{
	constexpr uint32 PPOState_magic = 0x50504F31; // PPO1
	// v2 embedded one record per rollout transition; v3 embeds a DRLX experience container.
	constexpr int32 PPOState_version = 3;
	constexpr int32 PPOState_legacy_version = 2;
	constexpr int32 Max_network_dimension = 65536;
	constexpr int32 Max_action_dimension = 4096;
	constexpr int32 Max_network_layers = 128;
	constexpr int64 Max_network_parameters = 10000000;
	constexpr int32 Max_rollout_capacity = 262144;
	constexpr int32 Max_update_epochs = 100;
	constexpr int64 Max_model_bytes = 512ll * 1024ll * 1024ll;
	constexpr int64 Max_sidecar_bytes = 256ll * 1024ll * 1024ll;
	constexpr int64 Max_rollout_memory_budget = 256ll * 1024ll * 1024ll;
	constexpr float Max_scalar_magnitude = 1.e20f;
	constexpr float Max_observation_magnitude = 1.e6f;
	constexpr float Max_reward_magnitude = 1.e6f;
	constexpr float Max_value_magnitude = 1.e12f;
	constexpr float Max_log_probability_magnitude = 1.e7f;
	constexpr float Max_gradient_magnitude = 1.e6f;
	constexpr float Max_learning_rate = 1.0f;
	constexpr float Max_loss_coefficient = 1.0f;
	constexpr float Min_allowed_log_std = -80.0f;
	constexpr float Max_allowed_log_std = 20.0f;
	constexpr float PPOLog_ratio_limit = 20.0f;
	constexpr double Log_two_pi = 1.83787706640934548356;
	constexpr double Minimum_advantage_variance = 1.e-12;

	struct FPPOParsed_state
	{
		int64 Actor_model_size = 0;
		uint32 Actor_model_crc = 0;
		int64 Value_model_size = 0;
		uint32 Value_model_crc = 0;
		int32 State_dim = 0;
		int32 Action_dim = 0;
		TArray<float> Action_low;
		TArray<float> Action_high;
		ENNOptimizer Optimizer = ENNOptimizer::Adam;
		float Actor_learning_rate = 0.0f;
		float Value_learning_rate = 0.0f;
		float Gamma = 0.0f;
		float Gae_lambda = 0.0f;
		float Clip_epsilon = 0.0f;
		float Entropy_coefficient = 0.0f;
		float Value_loss_coefficient = 0.0f;
		int32 Rollout_capacity = 0;
		int32 Minibatch_size = 0;
		int32 Update_epochs = 0;
		float Log_std_min = 0.0f;
		float Log_std_max = 0.0f;
		float Log_probability_epsilon = 0.0f;
		float Log_ratio_limit = 0.0f;
		bool bUse_seeded_random = false;
		int32 Random_seed = 0;
		int32 Policy_stream_state = 0;
		int32 Shuffle_stream_state = 0;
		int32 Update_counter = 0;
		bool bEvaluation_mode = false;
		float Last_approximate_kl = 0.0f;
		float Last_policy_objective = 0.0f;
		FRLExperienceStore Rollout_store;
		bool bLegacy_rollout_ignored = false;
		int32 Legacy_transition_count = 0;
	};

	bool PPOIs_reasonable_float(float Value)
	{
		return FMath::IsFinite(Value) && FMath::Abs(Value) <= Max_scalar_magnitude;
	}

	bool PPOIs_reasonable_array(const TArray<float>& Values)
	{
		for (const float Value : Values)
		{
			if (!PPOIs_reasonable_float(Value))
			{
				return false;
			}
		}
		return true;
	}

	bool PPOIs_bounded_float(float Value, float Magnitude_limit)
	{
		return FMath::IsFinite(Value) && FMath::IsFinite(Magnitude_limit)
			&& Magnitude_limit > 0.0f && FMath::Abs(Value) <= Magnitude_limit;
	}

	bool PPOIs_bounded_array(const TArray<float>& Values, float Magnitude_limit)
	{
		for (const float Value : Values)
		{
			if (!PPOIs_bounded_float(Value, Magnitude_limit))
			{
				return false;
			}
		}
		return true;
	}

	bool PPOTry_safe_float(double Value, float& Out_value, float Limit = Max_scalar_magnitude)
	{
		if (!FMath::IsFinite(Value) || !FMath::IsFinite(Limit) || Limit <= 0.0f)
		{
			return false;
		}
		Out_value = static_cast<float>(FMath::Clamp(Value,
			-static_cast<double>(Limit), static_cast<double>(Limit)));
		return FMath::IsFinite(Out_value);
	}

	bool PPOIs_valid_activation(ENNActivationFunction Activation)
	{
		switch (Activation)
		{
		case ENNActivationFunction::Sigmoid:
		case ENNActivationFunction::ReLU:
		case ENNActivationFunction::Leaky_relu:
		case ENNActivationFunction::Tanh:
		case ENNActivationFunction::Linear:
			return true;
		default:
			return false;
		}
	}

	bool PPOIs_valid_optimizer(ENNOptimizer Optimizer)
	{
		switch (Optimizer)
		{
		case ENNOptimizer::SGD:
		case ENNOptimizer::Adam:
		case ENNOptimizer::Rmsprop:
			return true;
		default:
			return false;
		}
	}

	bool PPOIs_valid_layer_configuration(const TArray<int32>& Layer_sizes,
		const TArray<ENNActivationFunction>& Activations)
	{
		if (Layer_sizes.Num() < 2 || Layer_sizes.Num() > Max_network_layers
			|| Activations.Num() != Layer_sizes.Num() - 1)
		{
			return false;
		}

		for (const int32 Layer_size : Layer_sizes)
		{
			if (Layer_size <= 0 || Layer_size > Max_network_dimension)
			{
				return false;
			}
		}
		for (const ENNActivationFunction Activation : Activations)
		{
			if (!PPOIs_valid_activation(Activation))
			{
				return false;
			}
		}

		int64 Parameter_count = 0;
		for (int32 Layer_index = 0; Layer_index + 1 < Layer_sizes.Num(); ++Layer_index)
		{
			Parameter_count += (static_cast<int64>(Layer_sizes[Layer_index]) + 1ll)
				* static_cast<int64>(Layer_sizes[Layer_index + 1]);
			if (Parameter_count > Max_network_parameters)
			{
				return false;
			}
		}
		return true;
	}

	bool PPOAre_valid_bounds(const TArray<float>& Action_low, const TArray<float>& Action_high,
		int32 Expected_dimension)
	{
		if (Expected_dimension <= 0 || Expected_dimension > Max_action_dimension
			|| Action_low.Num() != Expected_dimension || Action_high.Num() != Expected_dimension)
		{
			return false;
		}
		for (int32 Action_index = 0; Action_index < Expected_dimension; ++Action_index)
		{
			const double Low = static_cast<double>(Action_low[Action_index]);
			const double High = static_cast<double>(Action_high[Action_index]);
			const double Range = High - Low;
			const double Half_range = 0.5 * Range;
			const float Midpoint = static_cast<float>(Low + Half_range);
			if (!PPOIs_reasonable_float(Action_low[Action_index])
				|| !PPOIs_reasonable_float(Action_high[Action_index])
				|| !(Low < High) || !FMath::IsFinite(Range) || !FMath::IsFinite(Half_range)
				|| Half_range <= 0.0 || !FMath::IsFinite(FMath::Loge(Half_range))
				|| !(Midpoint > Action_low[Action_index] && Midpoint < Action_high[Action_index]))
			{
				return false;
			}
		}
		return true;
	}

	// Extra channels of a rollout step: pre-tanh action, old log probability, old value, advantage, return.
	FRLExperienceLayout PPOMake_rollout_layout(int32 State_dim, int32 Action_dim, int32 Capacity)
	{
		FRLExperienceLayout Layout;
		Layout.Capacity = Capacity;
		Layout.ObservationSize = State_dim;
		Layout.ActionSize = Action_dim;
		Layout.bTracksNextObservation = false;
		Layout.ExtraChannelSizes = { Action_dim, 1, 1, 1, 1 };
		return Layout;
	}

	bool PPOGet_transition_memory_size(int32 State_dim, int32 Action_dim, int64& Out_bytes)
	{
		Out_bytes = 0;
		if (State_dim <= 0 || State_dim > Max_network_dimension
			|| Action_dim <= 0 || Action_dim > Max_action_dimension)
		{
			return false;
		}
		const int64 Serialized_bytes = 3ll * sizeof(int32)
			+ static_cast<int64>(State_dim + 2 * Action_dim) * sizeof(float)
			+ 5ll * sizeof(float) + sizeof(uint8);
		Out_bytes = Serialized_bytes + static_cast<int64>(sizeof(FPPOTransition));
		return Out_bytes > 0 && Out_bytes <= Max_rollout_memory_budget;
	}

	bool PPOIs_valid_rollout_budget(int32 State_dim, int32 Action_dim, int32 Capacity)
	{
		int64 Transition_bytes = 0;
		const int64 Pending_sample_bytes = 4ll * static_cast<int64>(sizeof(TArray<float>))
			+ static_cast<int64>(State_dim + 3 * Action_dim) * sizeof(float)
			+ 2ll * sizeof(float);
		return Capacity > 0 && Capacity <= Max_rollout_capacity
			&& PPOGet_transition_memory_size(State_dim, Action_dim, Transition_bytes)
			&& Pending_sample_bytes > 0
			&& static_cast<int64>(Capacity) <= Max_rollout_memory_budget
				/ FMath::Max(Transition_bytes, Pending_sample_bytes);
	}

	bool PPOAre_valid_hyperparameters(
		float Actor_learning_rate,
		float Value_learning_rate,
		float Gamma,
		float Gae_lambda,
		float Clip_epsilon,
		float Entropy_coefficient,
		float Value_loss_coefficient,
		int32 Rollout_capacity,
		int32 Minibatch_size,
		int32 Update_epochs,
		float Log_std_min,
		float Log_std_max,
		float Log_probability_epsilon,
		float Log_ratio_limit)
	{
		return FMath::IsFinite(Actor_learning_rate) && Actor_learning_rate > 0.0f
			&& Actor_learning_rate <= Max_learning_rate
			&& FMath::IsFinite(Value_learning_rate) && Value_learning_rate > 0.0f
			&& Value_learning_rate <= Max_learning_rate
			&& FMath::IsFinite(Gamma) && Gamma >= 0.0f && Gamma <= 1.0f
			&& FMath::IsFinite(Gae_lambda) && Gae_lambda >= 0.0f && Gae_lambda <= 1.0f
			&& FMath::IsFinite(Clip_epsilon) && Clip_epsilon > 0.0f && Clip_epsilon <= 1.0f
			&& FMath::IsFinite(Entropy_coefficient) && Entropy_coefficient >= 0.0f
			&& Entropy_coefficient <= Max_loss_coefficient
			&& FMath::IsFinite(Value_loss_coefficient) && Value_loss_coefficient >= 0.0f
			&& Value_loss_coefficient <= Max_loss_coefficient
			&& Rollout_capacity > 0 && Rollout_capacity <= Max_rollout_capacity
			&& Minibatch_size > 0 && Minibatch_size <= Rollout_capacity
			&& Update_epochs > 0 && Update_epochs <= Max_update_epochs
			&& FMath::IsFinite(Log_std_min) && FMath::IsFinite(Log_std_max)
			&& Log_std_min >= Min_allowed_log_std && Log_std_max <= Max_allowed_log_std
			&& Log_std_min < Log_std_max
			&& FMath::IsFinite(Log_probability_epsilon)
			&& Log_probability_epsilon > 0.0f && Log_probability_epsilon < 0.1f
			&& FMath::IsFinite(Log_ratio_limit)
			&& Log_ratio_limit >= 1.0f && Log_ratio_limit <= 40.0f;
	}

	bool PPOIs_valid_relative_model_path(const FString& File_path)
	{
		FString Path_error;
		return RLPathPolicy::ValidateRelativePath(File_path, Path_error);
	}

	// Callers validate File_path first; an empty result can only follow a rejected path.
	FString PPOGet_model_path(const FString& File_path, const TCHAR* Suffix)
	{
		FString Absolute_path;
		FString Path_error;
		RLPathPolicy::ResolvePrefixedFile(
			RLPathPolicy::ERoot::SavedModels, File_path, Suffix, Absolute_path, Path_error);
		return Absolute_path;
	}

	FString PPOGet_state_path(const FString& File_path, const FString& State_suffix)
	{
		return PPOGet_model_path(File_path, *State_suffix);
	}

	void PPOWrite_float_array(FArchive& Archive, const TArray<float>& Values)
	{
		int32 Count = Values.Num();
		Archive << Count;
		for (float Value : Values)
		{
			Archive << Value;
		}
	}

	bool PPORead_float_array(FArchive& Archive, int32 Expected_count, int32 Maximum_count,
		TArray<float>& Out_values)
	{
		int32 Count = 0;
		Archive << Count;
		if (Archive.IsError() || Count < 0 || Count > Maximum_count
			|| (Expected_count >= 0 && Count != Expected_count))
		{
			return false;
		}
		Out_values.SetNumUninitialized(Count);
		for (float& Value : Out_values)
		{
			Archive << Value;
			if (Archive.IsError() || !PPOIs_reasonable_float(Value))
			{
				return false;
			}
		}
		return true;
	}

	bool PPOGet_file_fingerprint(const FString& Full_path, int64& Out_size, uint32& Out_crc)
	{
		Out_size = IFileManager::Get().FileSize(*Full_path);
		if (Out_size <= 0 || Out_size > Max_model_bytes || Out_size > MAX_int32)
		{
			return false;
		}
		TArray<uint8> Bytes;
		if (!FFileHelper::LoadFileToArray(Bytes, *Full_path)
			|| static_cast<int64>(Bytes.Num()) != Out_size)
		{
			return false;
		}
		Out_crc = FCrc::MemCrc32(Bytes.GetData(), Bytes.Num());
		return true;
	}

	bool PPOValidate_file_fingerprint(const FString& Full_path, int64 Expected_size, uint32 Expected_crc)
	{
		int64 Actual_size = 0;
		uint32 Actual_crc = 0;
		return PPOGet_file_fingerprint(Full_path, Actual_size, Actual_crc)
			&& Actual_size == Expected_size && Actual_crc == Expected_crc;
	}

	bool PPOIs_valid_transition(const FPPOTransition& Transition, int32 State_dim, int32 Action_dim,
		float Stability_epsilon)
	{
		if (Transition.State.Num() != State_dim
			|| Transition.Normalized_action.Num() != Action_dim
			|| Transition.Pre_tanh_action.Num() != Action_dim
			|| !PPOIs_bounded_array(Transition.State, Max_observation_magnitude)
			|| !PPOIs_reasonable_array(Transition.Normalized_action)
			|| !PPOIs_reasonable_array(Transition.Pre_tanh_action)
			|| !PPOIs_bounded_float(Transition.Reward, Max_reward_magnitude)
			|| !PPOIs_bounded_float(
				Transition.Old_log_probability, Max_log_probability_magnitude)
			|| !PPOIs_bounded_float(Transition.Old_value, Max_value_magnitude)
			|| !PPOIs_bounded_float(Transition.Advantage, Max_value_magnitude)
			|| !PPOIs_bounded_float(Transition.Return, Max_value_magnitude)
			|| !FMath::IsFinite(Stability_epsilon)
			|| Stability_epsilon <= 0.0f || Stability_epsilon >= 0.1f)
		{
			return false;
		}
		for (int32 Action_index = 0; Action_index < Action_dim; ++Action_index)
		{
			const float Normalized = Transition.Normalized_action[Action_index];
			const float Reconstructed = FMath::Tanh(Transition.Pre_tanh_action[Action_index]);
			if (Normalized < -1.0f || Normalized > 1.0f
				|| !FMath::IsFinite(Reconstructed)
				|| FMath::Abs(Reconstructed - Normalized) > 2.e-5f)
			{
				return false;
			}
		}
		return true;
	}

	bool PPORead_state(const FString& File_path, const FString& State_suffix,
		FPPOParsed_state& Out_state)
	{
		const FString State_path = PPOGet_state_path(File_path, State_suffix);
		const int64 State_size = IFileManager::Get().FileSize(*State_path);
		if (State_size <= static_cast<int64>(sizeof(uint32))
			|| State_size > Max_sidecar_bytes || State_size > MAX_int32)
		{
			return false;
		}
		TArray<uint8> Binary_data;
		if (!FFileHelper::LoadFileToArray(Binary_data, *State_path)
			|| static_cast<int64>(Binary_data.Num()) != State_size)
		{
			return false;
		}
		uint32 Stored_state_crc = 0;
		FMemory::Memcpy(&Stored_state_crc,
			Binary_data.GetData() + Binary_data.Num() - sizeof(uint32), sizeof(uint32));
		const uint32 Computed_state_crc = FCrc::MemCrc32(
			Binary_data.GetData(), Binary_data.Num() - sizeof(uint32));
		if (Stored_state_crc != Computed_state_crc)
		{
			return false;
		}

		FMemoryReader Archive(Binary_data, true);
		uint32 Magic = 0;
		int32 Version = 0;
		uint8 Optimizer_byte = 0;
		uint8 Seeded_byte = 0;
		uint8 Evaluation_byte = 0;
		int32 Transition_count = 0;

		Archive << Magic;
		Archive << Version;
		Archive << Out_state.Actor_model_size;
		Archive << Out_state.Actor_model_crc;
		Archive << Out_state.Value_model_size;
		Archive << Out_state.Value_model_crc;
		Archive << Out_state.State_dim;
		Archive << Out_state.Action_dim;
		if (Archive.IsError() || Magic != PPOState_magic
			|| (Version != PPOState_version && Version != PPOState_legacy_version)
			|| Out_state.Actor_model_size <= 0 || Out_state.Actor_model_size > Max_model_bytes
			|| Out_state.Value_model_size <= 0 || Out_state.Value_model_size > Max_model_bytes
			|| Out_state.State_dim <= 0 || Out_state.State_dim > Max_network_dimension
			|| Out_state.Action_dim <= 0 || Out_state.Action_dim > Max_action_dimension
			|| !PPORead_float_array(Archive, Out_state.Action_dim, Max_action_dimension, Out_state.Action_low)
			|| !PPORead_float_array(Archive, Out_state.Action_dim, Max_action_dimension, Out_state.Action_high))
		{
			return false;
		}

		Archive << Optimizer_byte;
		Archive << Out_state.Actor_learning_rate;
		Archive << Out_state.Value_learning_rate;
		Archive << Out_state.Gamma;
		Archive << Out_state.Gae_lambda;
		Archive << Out_state.Clip_epsilon;
		Archive << Out_state.Entropy_coefficient;
		Archive << Out_state.Value_loss_coefficient;
		Archive << Out_state.Rollout_capacity;
		Archive << Out_state.Minibatch_size;
		Archive << Out_state.Update_epochs;
		Archive << Out_state.Log_std_min;
		Archive << Out_state.Log_std_max;
		Archive << Out_state.Log_probability_epsilon;
		Archive << Out_state.Log_ratio_limit;
		Archive << Seeded_byte;
		Archive << Out_state.Random_seed;
		Archive << Out_state.Policy_stream_state;
		Archive << Out_state.Shuffle_stream_state;
		Archive << Out_state.Update_counter;
		Archive << Evaluation_byte;
		Archive << Out_state.Last_approximate_kl;
		Archive << Out_state.Last_policy_objective;
		if (Version == PPOState_legacy_version)
		{
			Archive << Transition_count;
		}

		Out_state.Optimizer = static_cast<ENNOptimizer>(Optimizer_byte);
		Out_state.bUse_seeded_random = Seeded_byte != 0;
		Out_state.bEvaluation_mode = Evaluation_byte != 0;
		bool bValid = !Archive.IsError()
			&& Seeded_byte <= 1 && Evaluation_byte <= 1
			&& PPOIs_valid_optimizer(Out_state.Optimizer)
			&& PPOAre_valid_bounds(Out_state.Action_low, Out_state.Action_high, Out_state.Action_dim)
			&& PPOAre_valid_hyperparameters(
				Out_state.Actor_learning_rate, Out_state.Value_learning_rate,
				Out_state.Gamma, Out_state.Gae_lambda, Out_state.Clip_epsilon,
				Out_state.Entropy_coefficient, Out_state.Value_loss_coefficient,
				Out_state.Rollout_capacity, Out_state.Minibatch_size, Out_state.Update_epochs,
				Out_state.Log_std_min, Out_state.Log_std_max,
				Out_state.Log_probability_epsilon, Out_state.Log_ratio_limit)
			&& PPOIs_valid_rollout_budget(
				Out_state.State_dim, Out_state.Action_dim, Out_state.Rollout_capacity)
			&& FMath::IsNearlyEqual(Out_state.Log_ratio_limit, PPOLog_ratio_limit)
			&& Out_state.Update_counter >= 0 && Out_state.Update_counter < MAX_int32
			&& PPOIs_reasonable_float(Out_state.Last_approximate_kl)
			&& Out_state.Last_approximate_kl >= 0.0f
			&& PPOIs_reasonable_float(Out_state.Last_policy_objective)
			&& (Version != PPOState_legacy_version
				|| (Transition_count >= 0 && Transition_count <= Out_state.Rollout_capacity));
		if (!bValid)
		{
			return false;
		}

		const FRLExperienceLayout Rollout_layout = PPOMake_rollout_layout(
			Out_state.State_dim, Out_state.Action_dim, Out_state.Rollout_capacity);
		if (Version == PPOState_legacy_version)
		{
			// A sidecar written before the experience store: its rollout is not read (the whole file is already
			// covered by the checksum), and the agent restarts with an empty rollout.
			FString Layout_error;
			if (!Out_state.Rollout_store.Initialize(Rollout_layout, Layout_error))
			{
				return false;
			}
			Out_state.bLegacy_rollout_ignored = true;
			Out_state.Legacy_transition_count = Transition_count;
			return true;
		}

		int32 Blob_size = 0;
		Archive << Blob_size;
		const int64 Remaining_bytes = Archive.TotalSize()
			- static_cast<int64>(sizeof(uint32)) - Archive.Tell();
		if (Archive.IsError() || Blob_size < 0 || static_cast<int64>(Blob_size) != Remaining_bytes)
		{
			return false;
		}
		TArray<uint8> Rollout_blob;
		Rollout_blob.SetNumUninitialized(Blob_size);
		Archive.Serialize(Rollout_blob.GetData(), Blob_size);
		FString Rollout_error;
		if (Archive.IsError()
			|| !Out_state.Rollout_store.DeserializeFromBytes(Rollout_blob, Rollout_error, &Rollout_layout))
		{
			return false;
		}
		uint32 Serialized_state_crc = 0;
		Archive << Serialized_state_crc;
		return !Archive.IsError() && Archive.Tell() == Archive.TotalSize()
			&& Serialized_state_crc == Stored_state_crc;
	}

	bool PPOLoad_valid_checkpoint_set(
		UObject* Outer,
		const FString& File_path,
		const FString& Actor_suffix,
		const FString& Value_suffix,
		const FString& State_suffix,
		FPPOParsed_state& Out_state,
		UNeuralNetwork*& Out_actor,
		UNeuralNetwork*& Out_value_network)
	{
		Out_actor = nullptr;
		Out_value_network = nullptr;
		if (!Outer)
		{
			return false;
		}

		FPPOParsed_state Candidate_state;
		if (!PPORead_state(File_path, State_suffix, Candidate_state)
			|| !PPOValidate_file_fingerprint(
				PPOGet_model_path(File_path, *Actor_suffix),
				Candidate_state.Actor_model_size, Candidate_state.Actor_model_crc)
			|| !PPOValidate_file_fingerprint(
				PPOGet_model_path(File_path, *Value_suffix),
				Candidate_state.Value_model_size, Candidate_state.Value_model_crc))
		{
			return false;
		}

		UNeuralNetwork* Candidate_actor = NewObject<UNeuralNetwork>(Outer);
		UNeuralNetwork* Candidate_value_network = NewObject<UNeuralNetwork>(Outer);
		if (!Candidate_actor || !Candidate_value_network
			|| !Candidate_actor->LoadModel(File_path + Actor_suffix)
			|| !Candidate_value_network->LoadModel(File_path + Value_suffix))
		{
			return false;
		}

		TArray<float> Zero_state;
		Zero_state.SetNumZeroed(Candidate_state.State_dim);
		const TArray<float> Actor_probe = Candidate_actor->Predict(Zero_state);
		const TArray<float> Value_probe = Candidate_value_network->Predict(Zero_state);
		if (Candidate_actor->GetInputLayerSize() != Candidate_state.State_dim
			|| Candidate_actor->GetOutputLayerSize() != 2 * Candidate_state.Action_dim
			|| Candidate_value_network->GetInputLayerSize() != Candidate_state.State_dim
			|| Candidate_value_network->GetOutputLayerSize() != 1
			|| Actor_probe.Num() != 2 * Candidate_state.Action_dim
			|| !PPOIs_reasonable_array(Actor_probe)
			|| Value_probe.Num() != 1 || !PPOIs_reasonable_array(Value_probe))
		{
			return false;
		}

		Out_state = MoveTemp(Candidate_state);
		Out_actor = Candidate_actor;
		Out_value_network = Candidate_value_network;
		return true;
	}
}

UPPOAgent::UPPOAgent()
{
	Actor = nullptr;
	Value_network = nullptr;
}

bool UPPOAgent::Is_finite_array(const TArray<float>& Values)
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

int32 UPPOAgent::Derive_seed(int32 Base_seed, uint32 Stream_offset)
{
	const uint32 Mixed_seed = static_cast<uint32>(Base_seed) + 0x9E3779B9u * Stream_offset;
	return static_cast<int32>(Mixed_seed & 0x7fffffffu);
}

void UPPOAgent::SetRandomSeed(int32 In_seed)
{
	Random_seed = In_seed;
	bUse_seeded_random = true;
	Policy_random_stream.Initialize(Derive_seed(In_seed, 3));
	Shuffle_random_stream.Initialize(Derive_seed(In_seed, 4));
	if (Actor)
	{
		Actor->SetRandomSeed(Derive_seed(In_seed, 1));
	}
	if (Value_network)
	{
		Value_network->SetRandomSeed(Derive_seed(In_seed, 2));
	}
}

float UPPOAgent::Rand_unit_policy()
{
	return bUse_seeded_random ? Policy_random_stream.FRand() : FMath::FRand();
}

int32 UPPOAgent::Rand_range_shuffle(int32 Minimum, int32 Maximum)
{
	return bUse_seeded_random
		? Shuffle_random_stream.RandRange(Minimum, Maximum)
		: FMath::RandRange(Minimum, Maximum);
}

float UPPOAgent::Sample_standard_gaussian()
{
	const double Uniform_one = FMath::Clamp(static_cast<double>(Rand_unit_policy()),
		1.e-12, 1.0 - 1.e-12);
	const double Uniform_two = FMath::Clamp(static_cast<double>(Rand_unit_policy()),
		0.0, 1.0 - 1.e-12);
	const double Radius = FMath::Sqrt(-2.0 * FMath::Loge(Uniform_one));
	const double Angle = 2.0 * PI * Uniform_two;
	float Sample = 0.0f;
	return PPOTry_safe_float(Radius * FMath::Cos(Angle), Sample, 16.0f) ? Sample : 0.0f;
}

bool UPPOAgent::Build_squashed_action_and_log_probability(
	const TArray<float>& Mu,
	const TArray<float>& Raw_log_std,
	const TArray<float>& Epsilon,
	const TArray<float>& In_action_low,
	const TArray<float>& In_action_high,
	float In_log_std_min,
	float In_log_std_max,
	float Stability_epsilon,
	FPPOPolicySample& Out_sample)
{
	Out_sample = FPPOPolicySample();
	const int32 Dimension = Mu.Num();
	if (Dimension <= 0 || Dimension > Max_action_dimension
		|| Raw_log_std.Num() != Dimension || Epsilon.Num() != Dimension
		|| !PPOIs_reasonable_array(Mu) || !PPOIs_reasonable_array(Raw_log_std)
		|| !PPOIs_reasonable_array(Epsilon)
		|| !PPOAre_valid_bounds(In_action_low, In_action_high, Dimension)
		|| !FMath::IsFinite(In_log_std_min) || !FMath::IsFinite(In_log_std_max)
		|| In_log_std_min < Min_allowed_log_std || In_log_std_max > Max_allowed_log_std
		|| In_log_std_min >= In_log_std_max
		|| !FMath::IsFinite(Stability_epsilon)
		|| Stability_epsilon <= 0.0f || Stability_epsilon >= 0.1f)
	{
		return false;
	}

	Out_sample.Normalized_action.SetNumUninitialized(Dimension);
	Out_sample.Physical_action.SetNumUninitialized(Dimension);
	Out_sample.Pre_tanh_action.SetNumUninitialized(Dimension);
	Out_sample.Log_std.SetNumUninitialized(Dimension);
	Out_sample.Standard_deviation.SetNumUninitialized(Dimension);
	for (int32 Action_index = 0; Action_index < Dimension; ++Action_index)
	{
		const double Log_std = FMath::Clamp(static_cast<double>(Raw_log_std[Action_index]),
			static_cast<double>(In_log_std_min), static_cast<double>(In_log_std_max));
		const double Standard_deviation = FMath::Exp(Log_std);
		const double Sampled_pre_tanh = static_cast<double>(Mu[Action_index])
			+ Standard_deviation * static_cast<double>(Epsilon[Action_index]);
		if (!FMath::IsFinite(Standard_deviation) || Standard_deviation <= 0.0
			|| !FMath::IsFinite(Sampled_pre_tanh)
			|| FMath::Abs(Sampled_pre_tanh) > static_cast<double>(Max_scalar_magnitude))
		{
			Out_sample = FPPOPolicySample();
			return false;
		}

		const double Normalized = FMath::Tanh(Sampled_pre_tanh);
		const double Low = static_cast<double>(In_action_low[Action_index]);
		const double High = static_cast<double>(In_action_high[Action_index]);
		const double Physical = Low + 0.5 * (Normalized + 1.0) * (High - Low);
		if (!PPOTry_safe_float(Normalized, Out_sample.Normalized_action[Action_index])
			|| !PPOTry_safe_float(FMath::Clamp(Physical, Low, High), Out_sample.Physical_action[Action_index])
			|| !PPOTry_safe_float(Sampled_pre_tanh, Out_sample.Pre_tanh_action[Action_index])
			|| !PPOTry_safe_float(Log_std, Out_sample.Log_std[Action_index])
			|| !PPOTry_safe_float(Standard_deviation, Out_sample.Standard_deviation[Action_index]))
		{
			Out_sample = FPPOPolicySample();
			return false;
		}
	}

	if (!Compute_action_log_probability(Mu, Raw_log_std, Out_sample.Pre_tanh_action,
		In_action_low, In_action_high, In_log_std_min, In_log_std_max,
		Stability_epsilon, Out_sample.Log_probability))
	{
		Out_sample = FPPOPolicySample();
		return false;
	}
	return true;
}

bool UPPOAgent::Compute_action_log_probability(
	const TArray<float>& Mu,
	const TArray<float>& Raw_log_std,
	const TArray<float>& Pre_tanh_action,
	const TArray<float>& In_action_low,
	const TArray<float>& In_action_high,
	float In_log_std_min,
	float In_log_std_max,
	float Stability_epsilon,
	float& Out_log_probability)
{
	Out_log_probability = 0.0f;
	const int32 Dimension = Mu.Num();
	if (Dimension <= 0 || Dimension > Max_action_dimension
		|| Raw_log_std.Num() != Dimension || Pre_tanh_action.Num() != Dimension
		|| !PPOIs_reasonable_array(Mu) || !PPOIs_reasonable_array(Raw_log_std)
		|| !PPOIs_reasonable_array(Pre_tanh_action)
		|| !PPOAre_valid_bounds(In_action_low, In_action_high, Dimension)
		|| !FMath::IsFinite(In_log_std_min) || !FMath::IsFinite(In_log_std_max)
		|| In_log_std_min < Min_allowed_log_std || In_log_std_max > Max_allowed_log_std
		|| In_log_std_min >= In_log_std_max
		|| !FMath::IsFinite(Stability_epsilon)
		|| Stability_epsilon <= 0.0f || Stability_epsilon >= 0.1f)
	{
		return false;
	}

	double Log_probability = 0.0;
	for (int32 Action_index = 0; Action_index < Dimension; ++Action_index)
	{
		const double Log_std = FMath::Clamp(static_cast<double>(Raw_log_std[Action_index]),
			static_cast<double>(In_log_std_min), static_cast<double>(In_log_std_max));
		const double Standard_deviation = FMath::Exp(Log_std);
		const double Difference = static_cast<double>(Pre_tanh_action[Action_index])
			- static_cast<double>(Mu[Action_index]);
		const double Z = Difference / Standard_deviation;
		const double Normalized = FMath::Tanh(static_cast<double>(Pre_tanh_action[Action_index]));
		const double Tanh_jacobian = 1.0 - Normalized * Normalized
			+ static_cast<double>(Stability_epsilon);
		const double Physical_scale = 0.5
			* (static_cast<double>(In_action_high[Action_index])
				- static_cast<double>(In_action_low[Action_index]));
		if (!FMath::IsFinite(Standard_deviation) || Standard_deviation <= 0.0
			|| !FMath::IsFinite(Z) || Tanh_jacobian <= 0.0
			|| !FMath::IsFinite(Tanh_jacobian) || Physical_scale <= 0.0
			|| !FMath::IsFinite(Physical_scale))
		{
			return false;
		}
		Log_probability += -0.5 * (Z * Z + 2.0 * Log_std + Log_two_pi)
			- FMath::Loge(Tanh_jacobian) - FMath::Loge(Physical_scale);
		if (!FMath::IsFinite(Log_probability))
		{
			return false;
		}
	}
	return PPOTry_safe_float(Log_probability, Out_log_probability);
}

bool UPPOAgent::Compute_generalized_advantage_estimation(
	const TArray<float>& Rewards,
	const TArray<bool>& Is_done,
	const TArray<float>& Values,
	float Last_value,
	float In_gamma,
	float In_gae_lambda,
	TArray<float>& Out_advantages,
	TArray<float>& Out_returns)
{
	Out_advantages.Empty();
	Out_returns.Empty();
	const int32 Count = Rewards.Num();
	if (Count <= 0 || Count > Max_rollout_capacity
		|| Is_done.Num() != Count || Values.Num() != Count
		|| !PPOIs_reasonable_array(Rewards) || !PPOIs_reasonable_array(Values)
		|| !PPOIs_reasonable_float(Last_value)
		|| !FMath::IsFinite(In_gamma) || In_gamma < 0.0f || In_gamma > 1.0f
		|| !FMath::IsFinite(In_gae_lambda) || In_gae_lambda < 0.0f || In_gae_lambda > 1.0f)
	{
		return false;
	}

	Out_advantages.SetNumZeroed(Count);
	Out_returns.SetNumZeroed(Count);
	double Next_advantage = 0.0;
	for (int32 Transition_index = Count - 1; Transition_index >= 0; --Transition_index)
	{
		const double Not_done = Is_done[Transition_index] ? 0.0 : 1.0;
		const double Next_value = Transition_index + 1 < Count
			? static_cast<double>(Values[Transition_index + 1])
			: static_cast<double>(Last_value);
		const double Delta = static_cast<double>(Rewards[Transition_index])
			+ static_cast<double>(In_gamma) * Not_done * Next_value
			- static_cast<double>(Values[Transition_index]);
		const double Advantage = Delta + static_cast<double>(In_gamma)
			* static_cast<double>(In_gae_lambda) * Not_done * Next_advantage;
		const double Return = Advantage + static_cast<double>(Values[Transition_index]);
		if (!PPOTry_safe_float(Advantage, Out_advantages[Transition_index])
			|| !PPOTry_safe_float(Return, Out_returns[Transition_index]))
		{
			Out_advantages.Empty();
			Out_returns.Empty();
			return false;
		}
		Next_advantage = static_cast<double>(Out_advantages[Transition_index]);
	}
	return true;
}

bool UPPOAgent::Normalize_advantages(TArray<float>& In_out_advantages)
{
	if (In_out_advantages.IsEmpty() || In_out_advantages.Num() > Max_rollout_capacity
		|| !PPOIs_reasonable_array(In_out_advantages))
	{
		return false;
	}

	double Mean = 0.0;
	double Sum_squared_deviation = 0.0;
	int32 Count = 0;
	for (const float Advantage : In_out_advantages)
	{
		++Count;
		const double Delta = static_cast<double>(Advantage) - Mean;
		Mean += Delta / static_cast<double>(Count);
		const double Delta_after_mean = static_cast<double>(Advantage) - Mean;
		Sum_squared_deviation += Delta * Delta_after_mean;
	}
	const double Variance = Sum_squared_deviation / static_cast<double>(In_out_advantages.Num());
	if (!FMath::IsFinite(Variance) || Variance <= Minimum_advantage_variance)
	{
		for (float& Advantage : In_out_advantages)
		{
			Advantage = 0.0f;
		}
		return true;
	}

	const double Standard_deviation = FMath::Sqrt(Variance);
	for (float& Advantage : In_out_advantages)
	{
		if (!PPOTry_safe_float((static_cast<double>(Advantage) - Mean) / Standard_deviation,
			Advantage, Max_gradient_magnitude))
		{
			return false;
		}
	}
	return true;
}

bool UPPOAgent::Compute_clipped_objective(
	float New_log_probability,
	float Old_log_probability,
	float Advantage,
	float In_clip_epsilon,
	float& Out_ratio,
	float& Out_objective,
	float& Out_log_probability_gradient,
	float& Out_approximate_kl)
{
	Out_ratio = 0.0f;
	Out_objective = 0.0f;
	Out_log_probability_gradient = 0.0f;
	Out_approximate_kl = 0.0f;
	if (!PPOIs_reasonable_float(New_log_probability)
		|| !PPOIs_reasonable_float(Old_log_probability)
		|| !PPOIs_reasonable_float(Advantage)
		|| !FMath::IsFinite(In_clip_epsilon)
		|| In_clip_epsilon <= 0.0f || In_clip_epsilon > 1.0f)
	{
		return false;
	}

	const double Raw_log_ratio = static_cast<double>(New_log_probability)
		- static_cast<double>(Old_log_probability);
	const double Safe_log_ratio = FMath::Clamp(Raw_log_ratio,
		-static_cast<double>(PPOLog_ratio_limit), static_cast<double>(PPOLog_ratio_limit));
	const double Ratio = FMath::Exp(Safe_log_ratio);
	const double Clipped_ratio = FMath::Clamp(Ratio,
		1.0 - static_cast<double>(In_clip_epsilon), 1.0 + static_cast<double>(In_clip_epsilon));
	const double Unclipped_objective = Ratio * static_cast<double>(Advantage);
	const double Clipped_objective = Clipped_ratio * static_cast<double>(Advantage);
	const double Objective = FMath::Min(Unclipped_objective, Clipped_objective);
	const bool bOn_clipped_plateau = (Advantage >= 0.0f
		&& Ratio > 1.0 + static_cast<double>(In_clip_epsilon))
		|| (Advantage < 0.0f
			&& Ratio < 1.0 - static_cast<double>(In_clip_epsilon));
	const double Gradient = bOn_clipped_plateau
		? 0.0 : static_cast<double>(Advantage) * Ratio;
	const double Approximate_kl = Ratio - 1.0 - Safe_log_ratio;

	return PPOTry_safe_float(Ratio, Out_ratio)
		&& PPOTry_safe_float(Objective, Out_objective)
		&& PPOTry_safe_float(Gradient, Out_log_probability_gradient, Max_gradient_magnitude)
		&& PPOTry_safe_float(FMath::Max(0.0, Approximate_kl), Out_approximate_kl);
}

bool UPPOAgent::Compute_policy_output_gradient(
	const TArray<float>& Mu,
	const TArray<float>& Raw_log_std,
	const TArray<float>& Pre_tanh_action,
	float Log_probability_objective_gradient,
	float In_entropy_coefficient,
	float In_log_std_min,
	float In_log_std_max,
	TArray<float>& Out_actor_gradient)
{
	Out_actor_gradient.Empty();
	const int32 Dimension = Mu.Num();
	if (Dimension <= 0 || Dimension > Max_action_dimension
		|| Raw_log_std.Num() != Dimension || Pre_tanh_action.Num() != Dimension
		|| !PPOIs_reasonable_array(Mu) || !PPOIs_reasonable_array(Raw_log_std)
		|| !PPOIs_reasonable_array(Pre_tanh_action)
		|| !PPOIs_reasonable_float(Log_probability_objective_gradient)
		|| !FMath::IsFinite(In_entropy_coefficient) || In_entropy_coefficient < 0.0f
		|| In_entropy_coefficient > Max_gradient_magnitude
		|| !FMath::IsFinite(In_log_std_min) || !FMath::IsFinite(In_log_std_max)
		|| In_log_std_min < Min_allowed_log_std || In_log_std_max > Max_allowed_log_std
		|| In_log_std_min >= In_log_std_max)
	{
		return false;
	}

	Out_actor_gradient.SetNumZeroed(2 * Dimension);
	for (int32 Action_index = 0; Action_index < Dimension; ++Action_index)
	{
		const double Raw = static_cast<double>(Raw_log_std[Action_index]);
		const double Log_std = FMath::Clamp(Raw,
			static_cast<double>(In_log_std_min), static_cast<double>(In_log_std_max));
		const double Standard_deviation = FMath::Exp(Log_std);
		const double Z = (static_cast<double>(Pre_tanh_action[Action_index])
			- static_cast<double>(Mu[Action_index])) / Standard_deviation;
		if (!FMath::IsFinite(Standard_deviation) || Standard_deviation <= 0.0
			|| !FMath::IsFinite(Z))
		{
			Out_actor_gradient.Empty();
			return false;
		}

		const double Mu_gradient = static_cast<double>(Log_probability_objective_gradient)
			* Z / Standard_deviation;
		const bool bClamp_derivative_active = Raw > static_cast<double>(In_log_std_min)
			&& Raw < static_cast<double>(In_log_std_max);
		const double Log_std_gradient = bClamp_derivative_active
			? static_cast<double>(Log_probability_objective_gradient) * (Z * Z - 1.0)
				+ static_cast<double>(In_entropy_coefficient)
			: 0.0;
		if (!PPOTry_safe_float(Mu_gradient, Out_actor_gradient[Action_index], Max_gradient_magnitude)
			|| !PPOTry_safe_float(Log_std_gradient,
				Out_actor_gradient[Dimension + Action_index], Max_gradient_magnitude))
		{
			Out_actor_gradient.Empty();
			return false;
		}
	}
	return true;
}

void UPPOAgent::InitializeAgent(
	const TArray<int32>& Actor_layer_sizes,
	const TArray<int32>& Value_layer_sizes,
	const TArray<ENNActivationFunction>& Actor_activations,
	const TArray<ENNActivationFunction>& Value_activations,
	const TArray<float>& In_action_low,
	const TArray<float>& In_action_high,
	ENNOptimizer In_optimizer,
	float In_actor_learning_rate,
	float In_value_learning_rate,
	float In_gamma,
	float In_gae_lambda,
	float In_clip_epsilon,
	float In_entropy_coefficient,
	float In_value_loss_coefficient,
	int32 In_rollout_size,
	int32 In_minibatch_size,
	int32 In_update_epochs,
	float In_log_std_min,
	float In_log_std_max)
{
	bIs_initialized = false;
	Actor = nullptr;
	Value_network = nullptr;
	Rollout_store.Reset();
	Pending_policy_samples.Empty();
	bPending_policy_sample_overflowed = false;
	State_dim = 0;
	Action_dim = 0;
	Action_low.Empty();
	Action_high.Empty();
	Update_counter = 0;
	Last_approximate_kl = 0.0f;
	Last_policy_objective = 0.0f;

	if (!PPOIs_valid_layer_configuration(Actor_layer_sizes, Actor_activations)
		|| !PPOIs_valid_layer_configuration(Value_layer_sizes, Value_activations)
		|| !PPOIs_valid_optimizer(In_optimizer))
	{
		UE_LOG(LogDeepRL, Error, TEXT("PPO InitializeAgent: Invalid network configuration or optimizer."));
		return;
	}

	const int32 New_action_dim = In_action_low.Num();
	const int32 New_state_dim = Actor_layer_sizes[0];
	if (!PPOAre_valid_bounds(In_action_low, In_action_high, New_action_dim)
		|| New_state_dim <= 0 || New_state_dim > Max_network_dimension
		|| In_action_high.Num() != New_action_dim
		|| Actor_layer_sizes.Last() != 2 * New_action_dim
		|| Value_layer_sizes[0] != New_state_dim
		|| Value_layer_sizes.Last() != 1)
	{
		UE_LOG(LogDeepRL, Error,
			TEXT("PPO InitializeAgent: State, action, bounds, or network dimensions are inconsistent."));
		return;
	}
	if (!PPOAre_valid_hyperparameters(
		In_actor_learning_rate, In_value_learning_rate, In_gamma, In_gae_lambda,
		In_clip_epsilon, In_entropy_coefficient, In_value_loss_coefficient,
		In_rollout_size, In_minibatch_size, In_update_epochs,
		In_log_std_min, In_log_std_max, Log_probability_epsilon, Log_ratio_limit)
		|| !PPOIs_valid_rollout_budget(New_state_dim, New_action_dim, In_rollout_size))
	{
		UE_LOG(LogDeepRL, Error, TEXT("PPO InitializeAgent: Invalid hyperparameters."));
		return;
	}

	TArray<ENNActivationFunction> Effective_actor_activations = Actor_activations;
	if (Effective_actor_activations.Last() != ENNActivationFunction::Linear)
	{
		UE_LOG(LogDeepRL, Warning,
			TEXT("PPO InitializeAgent: Actor output activation must be Linear; overriding it."));
		Effective_actor_activations.Last() = ENNActivationFunction::Linear;
	}
	TArray<ENNActivationFunction> Effective_value_activations = Value_activations;
	if (Effective_value_activations.Last() != ENNActivationFunction::Linear)
	{
		UE_LOG(LogDeepRL, Warning,
			TEXT("PPO InitializeAgent: Value output activation must be Linear; overriding it."));
		Effective_value_activations.Last() = ENNActivationFunction::Linear;
	}

	UNeuralNetwork* New_actor = NewObject<UNeuralNetwork>(this);
	UNeuralNetwork* New_value_network = NewObject<UNeuralNetwork>(this);
	if (!New_actor || !New_value_network)
	{
		UE_LOG(LogDeepRL, Error, TEXT("PPO InitializeAgent: Failed to allocate neural networks."));
		return;
	}
	if (bUse_seeded_random)
	{
		New_actor->SetRandomSeed(Derive_seed(Random_seed, 1));
		New_value_network->SetRandomSeed(Derive_seed(Random_seed, 2));
		Policy_random_stream.Initialize(Derive_seed(Random_seed, 3));
		Shuffle_random_stream.Initialize(Derive_seed(Random_seed, 4));
	}
	New_actor->CreateNeuralNetwork(Actor_layer_sizes.Num(), Actor_layer_sizes,
		Effective_actor_activations, In_optimizer, ENNWeightInit::Xavier,
		ENNLossType::Gradient_clipping, 1.0f);
	New_value_network->CreateNeuralNetwork(Value_layer_sizes.Num(), Value_layer_sizes,
		Effective_value_activations, In_optimizer, ENNWeightInit::Xavier,
		ENNLossType::Gradient_clipping, 1.0f);

	TArray<float> Zero_state;
	Zero_state.SetNumZeroed(New_state_dim);
	const TArray<float> Actor_probe = New_actor->Predict(Zero_state);
	const TArray<float> Value_probe = New_value_network->Predict(Zero_state);
	if (New_actor->GetInputLayerSize() != New_state_dim
		|| New_actor->GetOutputLayerSize() != 2 * New_action_dim
		|| New_value_network->GetInputLayerSize() != New_state_dim
		|| New_value_network->GetOutputLayerSize() != 1
		|| Actor_probe.Num() != 2 * New_action_dim || !PPOIs_reasonable_array(Actor_probe)
		|| Value_probe.Num() != 1 || !PPOIs_reasonable_array(Value_probe))
	{
		UE_LOG(LogDeepRL, Error, TEXT("PPO InitializeAgent: Neural-network creation failed validation."));
		return;
	}

	Actor = New_actor;
	Value_network = New_value_network;
	State_dim = New_state_dim;
	Action_dim = New_action_dim;
	Action_low = In_action_low;
	Action_high = In_action_high;
	Optimizer = In_optimizer;
	Actor_learning_rate = In_actor_learning_rate;
	Value_learning_rate = In_value_learning_rate;
	Gamma = In_gamma;
	Gae_lambda = In_gae_lambda;
	Clip_epsilon = In_clip_epsilon;
	Entropy_coefficient = In_entropy_coefficient;
	Value_loss_coefficient = In_value_loss_coefficient;
	Rollout_capacity = In_rollout_size;
	Minibatch_size = In_minibatch_size;
	Update_epochs = In_update_epochs;
	Log_std_min = In_log_std_min;
	Log_std_max = In_log_std_max;
	bEvaluation_mode = false;
	{
		FString Store_error;
		if (!Rollout_store.Initialize(PPOMake_rollout_layout(State_dim, Action_dim, Rollout_capacity), Store_error))
		{
			UE_LOG(LogDeepRL, Error, TEXT("PPO InitializeAgent: Cannot create the rollout store (%s)."), *Store_error);
			return;
		}
	}
	bIs_initialized = true;
}

bool UPPOAgent::Normalize_action_for_network(const TArray<float>& Physical_action,
	TArray<float>& Out_normalized_action) const
{
	Out_normalized_action.Empty();
	if (Action_dim <= 0 || Physical_action.Num() != Action_dim
		|| !PPOAre_valid_bounds(Action_low, Action_high, Action_dim)
		|| !PPOIs_reasonable_array(Physical_action))
	{
		return false;
	}

	Out_normalized_action.SetNumUninitialized(Action_dim);
	for (int32 Action_index = 0; Action_index < Action_dim; ++Action_index)
	{
		const double Low = static_cast<double>(Action_low[Action_index]);
		const double High = static_cast<double>(Action_high[Action_index]);
		const double Range = High - Low;
		const double Physical = static_cast<double>(Physical_action[Action_index]);
		const float Low_float = Action_low[Action_index];
		const float High_float = Action_high[Action_index];
		const double Low_ulp = FMath::Abs(static_cast<double>(
			std::nextafter(Low_float, -std::numeric_limits<float>::infinity())) - Low);
		const double High_ulp = FMath::Abs(static_cast<double>(
			std::nextafter(High_float, std::numeric_limits<float>::infinity())) - High);
		const double Tolerance = FMath::Min(
			2.0 * FMath::Max(Low_ulp, High_ulp), 1.e-6 * Range);
		if (Physical < Low - Tolerance || Physical > High + Tolerance)
		{
			Out_normalized_action.Empty();
			return false;
		}
		const double Normalized = 2.0 * (FMath::Clamp(Physical, Low, High) - Low) / Range - 1.0;
		if (!PPOTry_safe_float(FMath::Clamp(Normalized, -1.0, 1.0),
			Out_normalized_action[Action_index]))
		{
			Out_normalized_action.Empty();
			return false;
		}
	}
	return true;
}

bool UPPOAgent::Scale_action_to_environment(const TArray<float>& Normalized_action,
	TArray<float>& Out_physical_action) const
{
	Out_physical_action.Empty();
	if (Action_dim <= 0 || Normalized_action.Num() != Action_dim
		|| !PPOAre_valid_bounds(Action_low, Action_high, Action_dim)
		|| !PPOIs_reasonable_array(Normalized_action))
	{
		return false;
	}

	Out_physical_action.SetNumUninitialized(Action_dim);
	for (int32 Action_index = 0; Action_index < Action_dim; ++Action_index)
	{
		const double Normalized = static_cast<double>(Normalized_action[Action_index]);
		if (Normalized < -1.000001 || Normalized > 1.000001)
		{
			Out_physical_action.Empty();
			return false;
		}
		const double Low = static_cast<double>(Action_low[Action_index]);
		const double High = static_cast<double>(Action_high[Action_index]);
		const double Physical = Low + 0.5 * (FMath::Clamp(Normalized, -1.0, 1.0) + 1.0)
			* (High - Low);
		if (!PPOTry_safe_float(FMath::Clamp(Physical, Low, High),
			Out_physical_action[Action_index]))
		{
			Out_physical_action.Empty();
			return false;
		}
	}
	return true;
}

bool UPPOAgent::EvaluateStateValue(const TArray<float>& State, float& Out_value)
{
	Out_value = 0.0f;
	if (!bIs_initialized || !Value_network || State.Num() != State_dim
		|| !PPOIs_bounded_array(State, Max_observation_magnitude))
	{
		return false;
	}
	const TArray<float> Prediction = Value_network->Predict(State);
	if (Prediction.Num() != 1 || !PPOIs_bounded_float(Prediction[0], Max_value_magnitude))
	{
		return false;
	}
	Out_value = Prediction[0];
	return true;
}

bool UPPOAgent::SelectAction(const TArray<float>& State, bool bDeterministic,
	TArray<float>& Out_action, float& Out_log_probability, float& Out_value)
{
	Out_action.Empty();
	Out_log_probability = 0.0f;
	Out_value = 0.0f;
	if (!bIs_initialized || !Actor || !Value_network
		|| State.Num() != State_dim
		|| !PPOIs_bounded_array(State, Max_observation_magnitude))
	{
		UE_LOG(LogDeepRL, Error, TEXT("PPO SelectAction: Agent or state is invalid."));
		return false;
	}

	const TArray<float> Actor_output = Actor->Predict(State);
	const TArray<float> Value_output = Value_network->Predict(State);
	if (Actor_output.Num() != 2 * Action_dim || !Is_finite_array(Actor_output)
		|| Value_output.Num() != 1
		|| !PPOIs_bounded_float(Value_output[0], Max_value_magnitude))
	{
		UE_LOG(LogDeepRL, Error, TEXT("PPO SelectAction: Network prediction is invalid."));
		return false;
	}

	TArray<float> Mu;
	TArray<float> Raw_log_std;
	TArray<float> Epsilon;
	Mu.SetNumUninitialized(Action_dim);
	Raw_log_std.SetNumUninitialized(Action_dim);
	Epsilon.SetNumZeroed(Action_dim);
	const bool bUse_deterministic_action = bDeterministic || bEvaluation_mode;
	for (int32 Action_index = 0; Action_index < Action_dim; ++Action_index)
	{
		Mu[Action_index] = Actor_output[Action_index];
		Raw_log_std[Action_index] = Actor_output[Action_dim + Action_index];
		if (!bUse_deterministic_action)
		{
			Epsilon[Action_index] = Sample_standard_gaussian();
		}
	}

	FPPOPolicySample Sample;
	if (!Build_squashed_action_and_log_probability(Mu, Raw_log_std, Epsilon,
		Action_low, Action_high, Log_std_min, Log_std_max,
		Log_probability_epsilon, Sample))
	{
		UE_LOG(LogDeepRL, Error, TEXT("PPO SelectAction: Policy sample is invalid."));
		return false;
	}
	if (!bEvaluation_mode)
	{
		FPending_policy_sample Pending_sample;
		Pending_sample.State = State;
		Pending_sample.Physical_action = Sample.Physical_action;
		Pending_sample.Normalized_action = Sample.Normalized_action;
		Pending_sample.Pre_tanh_action = Sample.Pre_tanh_action;
		Pending_sample.Log_probability = Sample.Log_probability;
		Pending_sample.Value = Value_output[0];
		Pending_policy_samples.Add(MoveTemp(Pending_sample));
		const int32 Available_pending_slots = FMath::Max(0, Rollout_capacity - Rollout_store.GetCount());
		if (Pending_policy_samples.Num() > Available_pending_slots)
		{
			Pending_policy_samples.RemoveAt(0,
				Pending_policy_samples.Num() - Available_pending_slots, EAllowShrinking::No);
			bPending_policy_sample_overflowed = true;
		}
	}
	Out_action = MoveTemp(Sample.Physical_action);
	Out_log_probability = Sample.Log_probability;
	Out_value = Value_output[0];
	return true;
}

bool UPPOAgent::StoreTransition(const TArray<float>& State, const TArray<float>& Physical_action,
	float Reward, bool bIs_done, float Old_log_probability, float Old_value)
{
	if (!bIs_initialized || State.Num() != State_dim
		|| !PPOIs_bounded_array(State, Max_observation_magnitude)
		|| !PPOIs_bounded_float(Reward, Max_reward_magnitude)
		|| !PPOIs_bounded_float(Old_log_probability, Max_log_probability_magnitude)
		|| !PPOIs_bounded_float(Old_value, Max_value_magnitude))
	{
		UE_LOG(LogDeepRL, Error, TEXT("PPO StoreTransition: Transition contains invalid values."));
		return false;
	}
	if (Rollout_store.GetCount() >= Rollout_capacity)
	{
		UE_LOG(LogDeepRL, Warning,
			TEXT("PPO StoreTransition: Rollout is full; train or clear it before collecting more transitions."));
		return false;
	}

	TArray<float> Normalized_action;
	if (!Normalize_action_for_network(Physical_action, Normalized_action))
	{
		UE_LOG(LogDeepRL, Error, TEXT("PPO StoreTransition: Physical action is outside valid bounds."));
		return false;
	}
	TArray<float> Pre_tanh_action;
	int32 Pending_sample_index = INDEX_NONE;
	// FIFO disambiguates identical saturated tuples when callers preserve selection order.
	for (int32 Sample_index = 0; Sample_index < Pending_policy_samples.Num(); ++Sample_index)
	{
		const FPending_policy_sample& Pending_sample = Pending_policy_samples[Sample_index];
		if (Pending_sample.State == State
			&& Pending_sample.Physical_action == Physical_action
			&& Pending_sample.Log_probability == Old_log_probability
			&& Pending_sample.Value == Old_value)
		{
			Pending_sample_index = Sample_index;
			Normalized_action = Pending_sample.Normalized_action;
			Pre_tanh_action = Pending_sample.Pre_tanh_action;
			break;
		}
	}
	if (Pending_sample_index != INDEX_NONE)
	{
		Pending_policy_samples.RemoveAt(Pending_sample_index, 1, EAllowShrinking::No);
	}
	else
	{
		if (bPending_policy_sample_overflowed)
		{
			UE_LOG(LogDeepRL, Error,
				TEXT("PPO StoreTransition: The exact pending policy sample is no longer available."));
			return false;
		}
		Pre_tanh_action.SetNumUninitialized(Action_dim);
		const double Maximum_normalized = 1.0 - static_cast<double>(Log_probability_epsilon);
		for (int32 Action_index = 0; Action_index < Action_dim; ++Action_index)
		{
			const double Clamped_normalized = FMath::Clamp(
				static_cast<double>(Normalized_action[Action_index]),
				-Maximum_normalized, Maximum_normalized);
			const double Pre_tanh = 0.5 * FMath::Loge(
				(1.0 + Clamped_normalized) / (1.0 - Clamped_normalized));
			if (!PPOTry_safe_float(Clamped_normalized, Normalized_action[Action_index])
				|| !PPOTry_safe_float(Pre_tanh, Pre_tanh_action[Action_index]))
			{
				UE_LOG(LogDeepRL, Error, TEXT("PPO StoreTransition: Action reconstruction is invalid."));
				return false;
			}
		}
	}

	FPPOTransition Transition;
	Transition.State = State;
	Transition.Normalized_action = MoveTemp(Normalized_action);
	Transition.Pre_tanh_action = MoveTemp(Pre_tanh_action);
	Transition.Reward = Reward;
	Transition.bIs_done = bIs_done;
	Transition.Old_log_probability = Old_log_probability;
	Transition.Old_value = Old_value;
	Transition.Advantage = 0.0f;
	Transition.Return = 0.0f;
	if (!PPOIs_valid_transition(Transition, State_dim, Action_dim, Log_probability_epsilon))
	{
		UE_LOG(LogDeepRL, Error, TEXT("PPO StoreTransition: Reconstructed transition failed validation."));
		return false;
	}
	{
		TArray<float> Step_extras;
		Step_extras.Append(Transition.Pre_tanh_action);
		Step_extras.Add(Transition.Old_log_probability);
		Step_extras.Add(Transition.Old_value);
		Step_extras.Add(0.0f); // Advantage, filled by TrainAgent.
		Step_extras.Add(0.0f); // Return, filled by TrainAgent.
		FRLExperienceStepInput Step;
		Step.Observation = Transition.State;
		Step.Action = Transition.Normalized_action;
		Step.Reward = Transition.Reward;
		Step.bTerminated = Transition.bIs_done;
		Step.Extras = Step_extras;
		FString Store_error;
		if (!Rollout_store.AppendStep(Step, Store_error))
		{
			UE_LOG(LogDeepRL, Error, TEXT("PPO StoreTransition: The rollout store refused the transition (%s)."), *Store_error);
			return false;
		}
	}
	const int32 Available_pending_slots = FMath::Max(0, Rollout_capacity - Rollout_store.GetCount());
	if (Pending_policy_samples.Num() > Available_pending_slots)
	{
		Pending_policy_samples.RemoveAt(0,
			Pending_policy_samples.Num() - Available_pending_slots, EAllowShrinking::No);
		bPending_policy_sample_overflowed = true;
	}
	return true;
}

bool UPPOAgent::IsReadyToTrain() const
{
	return bIs_initialized && Rollout_capacity > 0 && Rollout_store.GetCount() >= Rollout_capacity;
}

int32 UPPOAgent::GetRolloutSize() const
{
	return Rollout_store.GetCount();
}

bool UPPOAgent::Get_rollout_transition(int32 Index, FPPOTransition& Out_transition) const
{
	Out_transition = FPPOTransition();
	FRLExperienceStepInfo Info;
	if (!Rollout_store.GetStepInfo(Index, Info))
	{
		return false;
	}
	TArray<float> Pre_tanh, Log_probability, Value, Advantage, Return;
	if (!Rollout_store.CopyObservation(Index, Out_transition.State)
		|| !Rollout_store.CopyAction(Index, Out_transition.Normalized_action)
		|| !Rollout_store.CopyExtraChannel(Index, 0, Pre_tanh)
		|| !Rollout_store.CopyExtraChannel(Index, 1, Log_probability)
		|| !Rollout_store.CopyExtraChannel(Index, 2, Value)
		|| !Rollout_store.CopyExtraChannel(Index, 3, Advantage)
		|| !Rollout_store.CopyExtraChannel(Index, 4, Return))
	{
		return false;
	}
	Out_transition.Pre_tanh_action = MoveTemp(Pre_tanh);
	Out_transition.Reward = Info.Reward;
	Out_transition.bIs_done = (Info.Flags & RLExperienceFlags::Terminated) != 0;
	Out_transition.Old_log_probability = Log_probability[0];
	Out_transition.Old_value = Value[0];
	Out_transition.Advantage = Advantage[0];
	Out_transition.Return = Return[0];
	return true;
}

void UPPOAgent::ClearRollout()
{
	Rollout_store.Clear();
	Pending_policy_samples.Reset();
	bPending_policy_sample_overflowed = false;
}

void UPPOAgent::SetEvaluationMode(bool bIn_evaluation_mode)
{
	bEvaluation_mode = bIn_evaluation_mode;
}

bool UPPOAgent::TrainAgent(const TArray<float>& Last_state, bool bLast_state_terminal)
{
	if (!bIs_initialized || !Actor || !Value_network)
	{
		UE_LOG(LogDeepRL, Error, TEXT("PPO TrainAgent: Agent is not initialized."));
		return false;
	}
	if (!IsReadyToTrain())
	{
		return false;
	}
	if (Update_counter >= MAX_int32)
	{
		UE_LOG(LogDeepRL, Error, TEXT("PPO TrainAgent: Update counter cannot be incremented safely."));
		return false;
	}
	if (!bLast_state_terminal
		&& (Last_state.Num() != State_dim
			|| !PPOIs_bounded_array(Last_state, Max_observation_magnitude)))
	{
		UE_LOG(LogDeepRL, Error,
			TEXT("PPO TrainAgent: A non-terminal rollout cut requires a valid Last_state."));
		return false;
	}
	// One ordered read of the whole rollout; the extra channels are [pre-tanh action, old log probability,
	// old value, advantage, return].
	FRLExperienceBatch Rollout_batch;
	FString Rollout_error;
	if (!Rollout_store.GetOrdered(Rollout_batch, Rollout_error))
	{
		UE_LOG(LogDeepRL, Error, TEXT("PPO TrainAgent: Rollout cannot be read (%s)."), *Rollout_error);
		return false;
	}
	const int32 Rollout_count = Rollout_batch.BatchSize;
	const int32 Extra_total = Action_dim + 4;
	for (int32 Row = 0; Row < Rollout_count; ++Row)
	{
		FPPOTransition Transition;
		if (!Get_rollout_transition(Row, Transition)
			|| !PPOIs_valid_transition(Transition, State_dim, Action_dim, Log_probability_epsilon))
		{
			UE_LOG(LogDeepRL, Error, TEXT("PPO TrainAgent: Rollout validation failed."));
			return false;
		}
	}

	float Last_value = 0.0f;
	if (!bLast_state_terminal && Rollout_batch.Terminated[Rollout_count - 1] == 0)
	{
		const TArray<float> Last_value_prediction = Value_network->Predict(Last_state);
		if (Last_value_prediction.Num() != 1
			|| !PPOIs_bounded_float(Last_value_prediction[0], Max_value_magnitude))
		{
			UE_LOG(LogDeepRL, Error, TEXT("PPO TrainAgent: Bootstrap value is invalid."));
			return false;
		}
		Last_value = Last_value_prediction[0];
	}

	TArray<float> Rewards;
	TArray<bool> Is_done;
	TArray<float> Values;
	Rewards.Reserve(Rollout_count);
	Is_done.Reserve(Rollout_count);
	Values.Reserve(Rollout_count);
	for (int32 Row = 0; Row < Rollout_count; ++Row)
	{
		Rewards.Add(Rollout_batch.Rewards[Row]);
		Is_done.Add(Rollout_batch.Terminated[Row] != 0);
		Values.Add(Rollout_batch.Extras[static_cast<int64>(Row) * Extra_total + Action_dim + 1]);
	}
	TArray<float> Advantages;
	TArray<float> Returns;
	if (!Compute_generalized_advantage_estimation(Rewards, Is_done, Values, Last_value,
		Gamma, Gae_lambda, Advantages, Returns)
		|| !PPOIs_bounded_array(Returns, Max_value_magnitude)
		|| !Normalize_advantages(Advantages)
		|| !PPOIs_bounded_array(Advantages, Max_value_magnitude))
	{
		UE_LOG(LogDeepRL, Error, TEXT("PPO TrainAgent: GAE computation failed."));
		return false;
	}
	for (int32 Row = 0; Row < Rollout_count; ++Row)
	{
		Rollout_store.SetExtraChannel(Row, 3, MakeArrayView(&Advantages[Row], 1));
		Rollout_store.SetExtraChannel(Row, 4, MakeArrayView(&Returns[Row], 1));
	}

	double Objective_sum = 0.0;
	double Approximate_kl_sum = 0.0;
	int64 Metric_sample_count = 0;
	TArray<int32> Indices;
	Indices.SetNumUninitialized(Rollout_count);
	for (int32 Epoch = 0; Epoch < Update_epochs; ++Epoch)
	{
		for (int32 Index = 0; Index < Indices.Num(); ++Index)
		{
			Indices[Index] = Index;
		}
		for (int32 Index = Indices.Num() - 1; Index > 0; --Index)
		{
			const int32 Swap_index = Rand_range_shuffle(0, Index);
			Indices.Swap(Index, Swap_index);
		}

		for (int32 Batch_start = 0; Batch_start < Indices.Num(); Batch_start += Minibatch_size)
		{
			const int32 Batch_count = FMath::Min(Minibatch_size, Indices.Num() - Batch_start);
			TArray<TArray<float>> Actor_inputs;
			TArray<TArray<float>> Actor_gradients;
			TArray<TArray<float>> Value_inputs;
			TArray<TArray<float>> Value_targets;
			TArray<float> Value_weights;
			Actor_inputs.Reserve(Batch_count);
			Actor_gradients.Reserve(Batch_count);
			Value_inputs.Reserve(Batch_count);
			Value_targets.Reserve(Batch_count);
			if (Value_loss_coefficient > 0.0f)
			{
				Value_weights.Init(Value_loss_coefficient, Batch_count);
			}

			for (int32 Batch_offset = 0; Batch_offset < Batch_count; ++Batch_offset)
			{
				const int32 Row = Indices[Batch_start + Batch_offset];
				const TArray<float> Row_state(Rollout_batch.Observations.GetData() + static_cast<int64>(Row) * State_dim, State_dim);
				const TArray<float> Row_pre_tanh(Rollout_batch.Extras.GetData() + static_cast<int64>(Row) * Extra_total, Action_dim);
				const float Row_old_log_probability = Rollout_batch.Extras[static_cast<int64>(Row) * Extra_total + Action_dim];
				const float Row_advantage = Advantages[Row];
				const float Row_return = Returns[Row];
				const TArray<float> Actor_output = Actor->Predict(Row_state);
				if (Actor_output.Num() != 2 * Action_dim || !Is_finite_array(Actor_output))
				{
					UE_LOG(LogDeepRL, Error, TEXT("PPO TrainAgent: Actor prediction became invalid."));
					return false;
				}

				TArray<float> Mu;
				TArray<float> Raw_log_std;
				Mu.SetNumUninitialized(Action_dim);
				Raw_log_std.SetNumUninitialized(Action_dim);
				for (int32 Action_index = 0; Action_index < Action_dim; ++Action_index)
				{
					Mu[Action_index] = Actor_output[Action_index];
					Raw_log_std[Action_index] = Actor_output[Action_dim + Action_index];
				}

				float New_log_probability = 0.0f;
				float Ratio = 0.0f;
				float Objective = 0.0f;
				float Log_probability_gradient = 0.0f;
				float Approximate_kl = 0.0f;
				TArray<float> Actor_gradient;
				if (!Compute_action_log_probability(Mu, Raw_log_std, Row_pre_tanh,
					Action_low, Action_high, Log_std_min, Log_std_max,
					Log_probability_epsilon, New_log_probability)
					|| !Compute_clipped_objective(New_log_probability, Row_old_log_probability,
						Row_advantage, Clip_epsilon, Ratio, Objective,
						Log_probability_gradient, Approximate_kl)
					|| !Compute_policy_output_gradient(Mu, Raw_log_std, Row_pre_tanh,
						Log_probability_gradient, Entropy_coefficient,
						Log_std_min, Log_std_max, Actor_gradient))
				{
					UE_LOG(LogDeepRL, Error, TEXT("PPO TrainAgent: Policy objective or gradient is invalid."));
					return false;
				}

				double Entropy = 0.0;
				for (const float Raw : Raw_log_std)
				{
					const double Effective_log_std = FMath::Clamp(static_cast<double>(Raw),
						static_cast<double>(Log_std_min), static_cast<double>(Log_std_max));
					Entropy += Effective_log_std + 0.5 * (1.0 + Log_two_pi);
				}
				const double Objective_with_entropy = static_cast<double>(Objective)
					+ static_cast<double>(Entropy_coefficient) * Entropy;
				if (!FMath::IsFinite(Objective_with_entropy))
				{
					UE_LOG(LogDeepRL, Error, TEXT("PPO TrainAgent: Objective metric is invalid."));
					return false;
				}

				Actor_inputs.Add(Row_state);
				Actor_gradients.Add(MoveTemp(Actor_gradient));
				Value_inputs.Add(Row_state);
				Value_targets.Add({ Row_return });
				Objective_sum += Objective_with_entropy;
				Approximate_kl_sum += static_cast<double>(Approximate_kl);
				++Metric_sample_count;
			}

			Actor->TrainWithOutputGradientBatch(Actor_inputs, Actor_gradients, Actor_learning_rate);
			if (Value_loss_coefficient > 0.0f)
			{
				const TArray<float> Value_errors = Value_network->TrainRegressionBatch(
					Value_inputs, Value_targets, Value_weights, Value_learning_rate);
				if (Value_errors.Num() != Batch_count || !Is_finite_array(Value_errors))
				{
					UE_LOG(LogDeepRL, Error, TEXT("PPO TrainAgent: Value regression failed."));
					return false;
				}
			}

			const TArray<float> Actor_probe = Actor->Predict(Actor_inputs[0]);
			const TArray<float> Value_probe = Value_network->Predict(Value_inputs[0]);
			if (Actor_probe.Num() != 2 * Action_dim || !PPOIs_reasonable_array(Actor_probe)
				|| Value_probe.Num() != 1 || !PPOIs_reasonable_array(Value_probe))
			{
				UE_LOG(LogDeepRL, Error, TEXT("PPO TrainAgent: Network update produced NaN or Inf."));
				return false;
			}
		}
	}

	if (Metric_sample_count <= 0
		|| !PPOTry_safe_float(Approximate_kl_sum / static_cast<double>(Metric_sample_count),
			Last_approximate_kl)
		|| !PPOTry_safe_float(Objective_sum / static_cast<double>(Metric_sample_count),
			Last_policy_objective))
	{
		UE_LOG(LogDeepRL, Error, TEXT("PPO TrainAgent: Final metrics are invalid."));
		return false;
	}
	Last_approximate_kl = FMath::Max(0.0f, Last_approximate_kl);
	++Update_counter;
	Rollout_store.Clear();
	Pending_policy_samples.Reset();
	bPending_policy_sample_overflowed = false;
	return true;
}

bool UPPOAgent::SaveAgent(const FString& File_path)
{
	if (!bIs_initialized || !Actor || !Value_network
		|| !Pending_policy_samples.IsEmpty() || bPending_policy_sample_overflowed
		|| !PPOIs_valid_relative_model_path(File_path))
	{
		UE_LOG(LogDeepRL, Error,
			TEXT("PPO SaveAgent: Agent, relative path, or pending action state is invalid."));
		return false;
	}

	const TArray<FString> Final_suffixes = {
		TEXT(".ppo.actor"), TEXT(".ppo.value"), TEXT(".ppo")
	};
	const TArray<FString> Temporary_suffixes = {
		TEXT(".ppo.actor.tmp"), TEXT(".ppo.value.tmp"), TEXT(".ppo.tmp")
	};
	const TArray<FString> Backup_suffixes = {
		TEXT(".ppo.actor.bak"), TEXT(".ppo.value.bak"), TEXT(".ppo.bak")
	};
	const TArray<FString> Backup_temporary_suffixes = {
		TEXT(".ppo.actor.bak.tmp"), TEXT(".ppo.value.bak.tmp"), TEXT(".ppo.bak.tmp")
	};
	TArray<FString> Final_paths;
	TArray<FString> Temporary_paths;
	TArray<FString> Backup_paths;
	TArray<FString> Backup_temporary_paths;
	for (int32 File_index = 0; File_index < Final_suffixes.Num(); ++File_index)
	{
		Final_paths.Add(PPOGet_model_path(File_path, *Final_suffixes[File_index]));
		Temporary_paths.Add(PPOGet_model_path(File_path, *Temporary_suffixes[File_index]));
		Backup_paths.Add(PPOGet_model_path(File_path, *Backup_suffixes[File_index]));
		Backup_temporary_paths.Add(
			PPOGet_model_path(File_path, *Backup_temporary_suffixes[File_index]));
	}

	IFileManager& File_manager = IFileManager::Get();
	for (const FString& Temporary_path : Temporary_paths)
	{
		File_manager.Delete(*Temporary_path, false, true, true);
	}
	for (const FString& Backup_temporary_path : Backup_temporary_paths)
	{
		File_manager.Delete(*Backup_temporary_path, false, true, true);
	}
	const auto Delete_temporary_sets = [
		&File_manager, &Temporary_paths, &Backup_temporary_paths]()
	{
		for (const FString& Temporary_path : Temporary_paths)
		{
			File_manager.Delete(*Temporary_path, false, true, true);
		}
		for (const FString& Backup_temporary_path : Backup_temporary_paths)
		{
			File_manager.Delete(*Backup_temporary_path, false, true, true);
		}
	};

	if (!Actor->SaveModel(File_path + Temporary_suffixes[0])
		|| !Value_network->SaveModel(File_path + Temporary_suffixes[1])
		|| !Save_training_state(File_path,
			Temporary_suffixes[0], Temporary_suffixes[1], Temporary_suffixes[2]))
	{
		Delete_temporary_sets();
		UE_LOG(LogDeepRL, Error, TEXT("PPO SaveAgent: Failed to save the complete agent."));
		return false;
	}

	FPPOParsed_state Staged_state;
	UNeuralNetwork* Staged_actor = nullptr;
	UNeuralNetwork* Staged_value_network = nullptr;
	if (!PPOLoad_valid_checkpoint_set(
		this, File_path,
		Temporary_suffixes[0], Temporary_suffixes[1], Temporary_suffixes[2],
		Staged_state, Staged_actor, Staged_value_network))
	{
		Delete_temporary_sets();
		UE_LOG(LogDeepRL, Error, TEXT("PPO SaveAgent: Staged checkpoint validation failed."));
		return false;
	}

	FPPOParsed_state Existing_state;
	UNeuralNetwork* Existing_actor = nullptr;
	UNeuralNetwork* Existing_value_network = nullptr;
	const bool bHas_valid_existing_set = PPOLoad_valid_checkpoint_set(
		this, File_path,
		Final_suffixes[0], Final_suffixes[1], Final_suffixes[2],
		Existing_state, Existing_actor, Existing_value_network);

	FPPOParsed_state Backup_state;
	UNeuralNetwork* Backup_actor = nullptr;
	UNeuralNetwork* Backup_value_network = nullptr;
	bool bHas_valid_backup_set = PPOLoad_valid_checkpoint_set(
		this, File_path,
		Backup_suffixes[0], Backup_suffixes[1], Backup_suffixes[2],
		Backup_state, Backup_actor, Backup_value_network);

	// When a canonical checkpoint is valid, it must become the exact rollback generation.
	// Build and validate that generation under separate names before replacing an older backup.
	if (bHas_valid_existing_set)
	{
		bool bCopied_backup_temporary_set = true;
		for (int32 File_index = 0; File_index < Final_paths.Num(); ++File_index)
		{
			if (File_manager.Copy(
				*Backup_temporary_paths[File_index], *Final_paths[File_index],
				true, true) != COPY_OK)
			{
				bCopied_backup_temporary_set = false;
				break;
			}
		}

		FPPOParsed_state Backup_temporary_state;
		UNeuralNetwork* Backup_temporary_actor = nullptr;
		UNeuralNetwork* Backup_temporary_value_network = nullptr;
		const bool bHas_valid_backup_temporary_set = bCopied_backup_temporary_set
			&& PPOLoad_valid_checkpoint_set(
				this, File_path,
				Backup_temporary_suffixes[0], Backup_temporary_suffixes[1],
				Backup_temporary_suffixes[2],
				Backup_temporary_state, Backup_temporary_actor,
				Backup_temporary_value_network);
		if (!bHas_valid_backup_temporary_set)
		{
			Delete_temporary_sets();
			UE_LOG(LogDeepRL, Error, TEXT("PPO SaveAgent: Could not preserve the previous checkpoint."));
			return false;
		}

		bool bPublished_backup_set = true;
		for (int32 File_index = 0; File_index < Backup_paths.Num(); ++File_index)
		{
			if (!File_manager.Move(
				*Backup_paths[File_index], *Backup_temporary_paths[File_index],
				true, true, false, true))
			{
				bPublished_backup_set = false;
				break;
			}
		}

		FPPOParsed_state Published_backup_state;
		UNeuralNetwork* Published_backup_actor = nullptr;
		UNeuralNetwork* Published_backup_value_network = nullptr;
		bHas_valid_backup_set = bPublished_backup_set
			&& PPOLoad_valid_checkpoint_set(
				this, File_path,
				Backup_suffixes[0], Backup_suffixes[1], Backup_suffixes[2],
				Published_backup_state, Published_backup_actor,
				Published_backup_value_network);
		if (!bHas_valid_backup_set)
		{
			Delete_temporary_sets();
			UE_LOG(LogDeepRL, Error,
				TEXT("PPO SaveAgent: Previous checkpoint backup validation failed."));
			return false;
		}
	}

	const auto Restore_or_remove_partial_publication = [
		this, &File_manager, &File_path, &Final_paths, &Final_suffixes,
		&Backup_paths, &Backup_suffixes, bHas_valid_backup_set]()
	{
		if (bHas_valid_backup_set)
		{
			bool bCopied_restore_set = true;
			for (int32 File_index = 0; File_index < Final_paths.Num(); ++File_index)
			{
				bCopied_restore_set = bCopied_restore_set
					&& File_manager.Copy(*Final_paths[File_index], *Backup_paths[File_index],
						true, true) == COPY_OK;
			}
			FPPOParsed_state Restored_state;
			UNeuralNetwork* Restored_actor = nullptr;
			UNeuralNetwork* Restored_value_network = nullptr;
			const bool bRestored_canonical = bCopied_restore_set
				&& PPOLoad_valid_checkpoint_set(
					this, File_path,
					Final_suffixes[0], Final_suffixes[1], Final_suffixes[2],
					Restored_state, Restored_actor, Restored_value_network);
			if (!bRestored_canonical)
			{
				UE_LOG(LogDeepRL, Error,
					TEXT("PPO SaveAgent: Canonical restore failed; the validated backup remains available."));
			}
		}
		else
		{
			for (const FString& Final_path : Final_paths)
			{
				File_manager.Delete(*Final_path, false, true, true);
			}
		}
	};

	for (int32 File_index = 0; File_index < Final_paths.Num(); ++File_index)
	{
		if (!File_manager.Move(*Final_paths[File_index], *Temporary_paths[File_index],
			true, true, false, true))
		{
			Restore_or_remove_partial_publication();
			Delete_temporary_sets();
			UE_LOG(LogDeepRL, Error, TEXT("PPO SaveAgent: Checkpoint publication failed."));
			return false;
		}
	}

	FPPOParsed_state Published_state;
	UNeuralNetwork* Published_actor = nullptr;
	UNeuralNetwork* Published_value_network = nullptr;
	if (!PPOLoad_valid_checkpoint_set(
		this, File_path,
		Final_suffixes[0], Final_suffixes[1], Final_suffixes[2],
		Published_state, Published_actor, Published_value_network))
	{
		Restore_or_remove_partial_publication();
		Delete_temporary_sets();
		UE_LOG(LogDeepRL, Error, TEXT("PPO SaveAgent: Published checkpoint validation failed."));
		return false;
	}
	for (const FString& Backup_path : Backup_paths)
	{
		File_manager.Delete(*Backup_path, false, true, true);
	}
	Delete_temporary_sets();
	return true;
}

bool UPPOAgent::Save_training_state(const FString& File_path,
	const FString& Actor_suffix, const FString& Value_suffix,
	const FString& State_suffix) const
{
	if (!bIs_initialized || Rollout_store.GetCount() > Rollout_capacity
		|| !PPOAre_valid_bounds(Action_low, Action_high, Action_dim)
		|| !PPOAre_valid_hyperparameters(
			Actor_learning_rate, Value_learning_rate, Gamma, Gae_lambda,
			Clip_epsilon, Entropy_coefficient, Value_loss_coefficient,
			Rollout_capacity, Minibatch_size, Update_epochs,
			Log_std_min, Log_std_max, Log_probability_epsilon, Log_ratio_limit)
		|| !PPOIs_valid_rollout_budget(State_dim, Action_dim, Rollout_capacity)
		|| !FMath::IsNearlyEqual(Log_ratio_limit, PPOLog_ratio_limit)
		|| Update_counter < 0 || Update_counter >= MAX_int32
		|| !PPOIs_reasonable_float(Last_approximate_kl) || Last_approximate_kl < 0.0f
		|| !PPOIs_reasonable_float(Last_policy_objective))
	{
		return false;
	}
	TArray<uint8> Rollout_blob;
	FString Rollout_error;
	if (!Rollout_store.SerializeToBytes(Rollout_blob, Rollout_error)
		|| static_cast<int64>(Rollout_blob.Num()) > Max_sidecar_bytes - 4096ll)
	{
		return false;
	}

	int64 Actor_model_size = 0;
	uint32 Actor_model_crc = 0;
	int64 Value_model_size = 0;
	uint32 Value_model_crc = 0;
	if (!PPOGet_file_fingerprint(PPOGet_model_path(File_path, *Actor_suffix),
		Actor_model_size, Actor_model_crc)
		|| !PPOGet_file_fingerprint(PPOGet_model_path(File_path, *Value_suffix),
			Value_model_size, Value_model_crc))
	{
		return false;
	}

	FBufferArchive Archive;
	uint32 Magic = PPOState_magic;
	int32 Version = PPOState_version;
	uint8 Optimizer_byte = static_cast<uint8>(Optimizer);
	uint8 Seeded_byte = bUse_seeded_random ? 1 : 0;
	int32 Policy_stream_state = bUse_seeded_random
		? Policy_random_stream.GetCurrentSeed() : 0;
	int32 Shuffle_stream_state = bUse_seeded_random
		? Shuffle_random_stream.GetCurrentSeed() : 0;
	uint8 Evaluation_byte = bEvaluation_mode ? 1 : 0;

	Archive << Magic;
	Archive << Version;
	Archive << Actor_model_size;
	Archive << Actor_model_crc;
	Archive << Value_model_size;
	Archive << Value_model_crc;
	int32 Saved_state_dim = State_dim;
	int32 Saved_action_dim = Action_dim;
	Archive << Saved_state_dim;
	Archive << Saved_action_dim;
	PPOWrite_float_array(Archive, Action_low);
	PPOWrite_float_array(Archive, Action_high);
	Archive << Optimizer_byte;
	float Saved_actor_learning_rate = Actor_learning_rate;
	float Saved_value_learning_rate = Value_learning_rate;
	float Saved_gamma = Gamma;
	float Saved_gae_lambda = Gae_lambda;
	float Saved_clip_epsilon = Clip_epsilon;
	float Saved_entropy_coefficient = Entropy_coefficient;
	float Saved_value_loss_coefficient = Value_loss_coefficient;
	int32 Saved_rollout_capacity = Rollout_capacity;
	int32 Saved_minibatch_size = Minibatch_size;
	int32 Saved_update_epochs = Update_epochs;
	float Saved_log_std_min = Log_std_min;
	float Saved_log_std_max = Log_std_max;
	float Saved_log_probability_epsilon = Log_probability_epsilon;
	float Saved_log_ratio_limit = Log_ratio_limit;
	int32 Saved_random_seed = Random_seed;
	int32 Saved_update_counter = Update_counter;
	float Saved_last_approximate_kl = Last_approximate_kl;
	float Saved_last_policy_objective = Last_policy_objective;
	Archive << Saved_actor_learning_rate;
	Archive << Saved_value_learning_rate;
	Archive << Saved_gamma;
	Archive << Saved_gae_lambda;
	Archive << Saved_clip_epsilon;
	Archive << Saved_entropy_coefficient;
	Archive << Saved_value_loss_coefficient;
	Archive << Saved_rollout_capacity;
	Archive << Saved_minibatch_size;
	Archive << Saved_update_epochs;
	Archive << Saved_log_std_min;
	Archive << Saved_log_std_max;
	Archive << Saved_log_probability_epsilon;
	Archive << Saved_log_ratio_limit;
	Archive << Seeded_byte;
	Archive << Saved_random_seed;
	Archive << Policy_stream_state;
	Archive << Shuffle_stream_state;
	Archive << Saved_update_counter;
	Archive << Evaluation_byte;
	Archive << Saved_last_approximate_kl;
	Archive << Saved_last_policy_objective;
	Archive << Rollout_blob;
	if (Archive.IsError()
		|| static_cast<int64>(Archive.Num()) > Max_sidecar_bytes - static_cast<int64>(sizeof(uint32)))
	{
		Archive.Empty();
		return false;
	}
	uint32 State_crc = FCrc::MemCrc32(Archive.GetData(), Archive.Num());
	Archive << State_crc;

	const bool bSaved = !Archive.IsError()
		&& static_cast<int64>(Archive.Num()) <= Max_sidecar_bytes
		&& FFileHelper::SaveArrayToFile(Archive, *PPOGet_state_path(File_path, State_suffix));
	Archive.FlushCache();
	Archive.Empty();
	return bSaved;
}

bool UPPOAgent::LoadAgent(const FString& File_path)
{
	if (!PPOIs_valid_relative_model_path(File_path))
	{
		UE_LOG(LogDeepRL, Error, TEXT("PPO LoadAgent: Relative path is invalid."));
		return false;
	}

	FPPOParsed_state Parsed_state;
	UNeuralNetwork* Loaded_actor = nullptr;
	UNeuralNetwork* Loaded_value_network = nullptr;

	bool bLoaded_backup = false;
	if (!PPOLoad_valid_checkpoint_set(
		this, File_path,
		TEXT(".ppo.actor"), TEXT(".ppo.value"), TEXT(".ppo"),
		Parsed_state, Loaded_actor, Loaded_value_network))
	{
		bLoaded_backup = PPOLoad_valid_checkpoint_set(
			this, File_path,
			TEXT(".ppo.actor.bak"), TEXT(".ppo.value.bak"), TEXT(".ppo.bak"),
			Parsed_state, Loaded_actor, Loaded_value_network);
		if (!bLoaded_backup)
		{
			UE_LOG(LogDeepRL, Error,
				TEXT("PPO LoadAgent: No complete valid checkpoint or backup set was found."));
			return false;
		}
	}
	if (bLoaded_backup)
	{
		UE_LOG(LogDeepRL, Warning,
			TEXT("PPO LoadAgent: Recovered the last complete backup checkpoint."));
	}

	Actor = Loaded_actor;
	Value_network = Loaded_value_network;
	State_dim = Parsed_state.State_dim;
	Action_dim = Parsed_state.Action_dim;
	Action_low = MoveTemp(Parsed_state.Action_low);
	Action_high = MoveTemp(Parsed_state.Action_high);
	Optimizer = Parsed_state.Optimizer;
	Actor_learning_rate = Parsed_state.Actor_learning_rate;
	Value_learning_rate = Parsed_state.Value_learning_rate;
	Gamma = Parsed_state.Gamma;
	Gae_lambda = Parsed_state.Gae_lambda;
	Clip_epsilon = Parsed_state.Clip_epsilon;
	Entropy_coefficient = Parsed_state.Entropy_coefficient;
	Value_loss_coefficient = Parsed_state.Value_loss_coefficient;
	Rollout_capacity = Parsed_state.Rollout_capacity;
	Minibatch_size = Parsed_state.Minibatch_size;
	Update_epochs = Parsed_state.Update_epochs;
	Log_std_min = Parsed_state.Log_std_min;
	Log_std_max = Parsed_state.Log_std_max;
	Log_probability_epsilon = Parsed_state.Log_probability_epsilon;
	Log_ratio_limit = Parsed_state.Log_ratio_limit;
	Random_seed = Parsed_state.Random_seed;
	bUse_seeded_random = Parsed_state.bUse_seeded_random;
	Policy_random_stream.Initialize(Parsed_state.Policy_stream_state);
	Shuffle_random_stream.Initialize(Parsed_state.Shuffle_stream_state);
	Update_counter = Parsed_state.Update_counter;
	bEvaluation_mode = Parsed_state.bEvaluation_mode;
	Last_approximate_kl = Parsed_state.Last_approximate_kl;
	Last_policy_objective = Parsed_state.Last_policy_objective;
	Rollout_store = MoveTemp(Parsed_state.Rollout_store);
	if (Parsed_state.bLegacy_rollout_ignored)
	{
		UE_LOG(LogDeepRL, Warning,
			TEXT("PPO LoadAgent: Legacy rollout (sidecar version %d, %d transitions) ignored; the agent restarts with an empty rollout."),
			PPOState_legacy_version, Parsed_state.Legacy_transition_count);
	}
	Pending_policy_samples.Reset();
	bPending_policy_sample_overflowed = false;
	bIs_initialized = true;
	return true;
}
