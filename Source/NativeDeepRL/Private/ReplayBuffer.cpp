// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "ReplayBuffer.h"
#include "NativeDeepRL.h"
#include "Serialization/Archive.h"

namespace
{
	/** Number of discrete actions accepted when the layout is inferred from the first transition. */
	constexpr int32 ReplayBufferInferredActionCount = RLExperienceLimits::MaxActionSize * 16;
}

UReplayBuffer::UReplayBuffer()
{
	MaxSize = 0;
}

void UReplayBuffer::InitializeBuffer(int32 Size)
{
	if (Size <= 0 || Size > RLExperienceLimits::MaxCapacity)
	{
		UE_LOG(LogDeepRL, Warning, TEXT("InitializeBuffer: Buffer size must be in [1, %d]. Size provided: %d"), RLExperienceLimits::MaxCapacity, Size);
		MaxSize = 0;
		Store.Reset();
		return;
	}
	MaxSize = Size;
	Store.Reset();
	if (bStoreSeeded)
	{
		Store.SetSeed(StoreSeed);
	}
	UE_LOG(LogDeepRL, Log, TEXT("Replay Buffer Initialized with MaxSize: %d"), MaxSize);
}

bool UReplayBuffer::ConfigureLayout(int32 ObservationSize, int32 NumActions, FString& OutError)
{
	if (MaxSize <= 0)
	{
		OutError = TEXT("the buffer capacity is not set; call InitializeBuffer first");
		return false;
	}
	FRLExperienceLayout Layout;
	Layout.Capacity = MaxSize;
	Layout.ObservationSize = ObservationSize;
	Layout.ActionSize = 1;
	Layout.bDiscreteAction = true;
	Layout.DiscreteActionCount = NumActions;
	return Store.Initialize(Layout, OutError);
}

void UReplayBuffer::AddTransition(const TArray<float>& State, int32 Action, float Reward, const TArray<float>& NextState, bool bIsDone)
{
	if (MaxSize <= 0)
	{
		UE_LOG(LogDeepRL, Warning, TEXT("AddTransition: Buffer not initialized or size is zero."));
		return;
	}
	FString Error;
	if (!Store.IsInitialized() && !ConfigureLayout(State.Num(), ReplayBufferInferredActionCount, Error))
	{
		UE_LOG(LogDeepRL, Warning, TEXT("AddTransition: Cannot infer the replay layout from the first transition (%s)."), *Error);
		return;
	}
	const float ActionValue = static_cast<float>(Action);
	FRLExperienceStepInput Step;
	Step.Observation = State;
	Step.Action = MakeArrayView(&ActionValue, 1);
	Step.Reward = Reward;
	Step.bTerminated = bIsDone;
	Step.NextObservation = NextState;
	if (!Store.AppendStep(Step, Error))
	{
		UE_LOG(LogDeepRL, Warning, TEXT("AddTransition: Transition rejected (%s)."), *Error);
	}
}

int32 UReplayBuffer::GetCurrentSize() const
{
	return Store.IsInitialized() ? Store.GetCount() : 0;
}

int32 UReplayBuffer::GetMaxSize() const
{
	return MaxSize;
}

bool UReplayBuffer::IsReadyForSampling(int32 BatchSize) const
{
	// Sampling requires a positive batch size no larger than the current step count.
	return GetCurrentSize() >= BatchSize && BatchSize > 0;
}

bool UReplayBuffer::SaveToArchive(FArchive& Archive) const
{
	TArray<uint8> Container;
	FString Error;
	if (!Store.SerializeToBytes(Container, Error))
	{
		UE_LOG(LogDeepRL, Error, TEXT("SaveToArchive: Replay buffer state is invalid (%s)."), *Error);
		return false;
	}
	int32 ContainerSize = Container.Num();
	Archive << ContainerSize;
	Archive.Serialize(Container.GetData(), ContainerSize);
	return !Archive.IsError();
}

bool UReplayBuffer::LoadFromArchive(FArchive& Archive)
{
	int32 ContainerSize = 0;
	Archive << ContainerSize;
	if (Archive.IsError() || ContainerSize < 0 || static_cast<int64>(ContainerSize) > Archive.TotalSize() - Archive.Tell())
	{
		UE_LOG(LogDeepRL, Error, TEXT("LoadFromArchive: Invalid replay container size."));
		return false;
	}
	TArray<uint8> Container;
	Container.SetNumUninitialized(ContainerSize);
	Archive.Serialize(Container.GetData(), ContainerSize);
	if (Archive.IsError())
	{
		return false;
	}

	// The configured capacity wins over the stored one. Without a layout yet, the stored layout is borrowed.
	FString Error;
	FRLExperienceLayout ExpectedLayout = Store.GetLayout();
	bool bHaveExpectedLayout = Store.IsInitialized();
	if (!bHaveExpectedLayout && MaxSize > 0)
	{
		FRLExperienceStore Probe;
		if (Probe.DeserializeFromBytes(Container, Error))
		{
			ExpectedLayout = Probe.GetLayout();
			ExpectedLayout.Capacity = MaxSize;
			bHaveExpectedLayout = true;
		}
	}
	int32 StoredCapacity = 0;
	if (!Store.DeserializeFromBytes(Container, Error, bHaveExpectedLayout ? &ExpectedLayout : nullptr, &StoredCapacity))
	{
		UE_LOG(LogDeepRL, Error, TEXT("LoadFromArchive: The replay container is invalid (%s)."), *Error);
		return false;
	}
	if (MaxSize > 0 && StoredCapacity != Store.GetCapacity())
	{
		UE_LOG(LogDeepRL, Warning,
			TEXT("LoadFromArchive: Saved replay capacity %d differs from configured capacity %d; keeping the configured capacity and loading the %d most recent steps."),
			StoredCapacity, Store.GetCapacity(), Store.GetCount());
	}
	MaxSize = Store.GetCapacity();
	UE_LOG(LogDeepRL, Log, TEXT("Replay buffer restored with %d/%d steps."), Store.GetCount(), MaxSize);
	return true;
}

void UReplayBuffer::SetRandomSeed(int32 InSeed)
{
	StoreSeed = InSeed;
	bStoreSeeded = true;
	Store.SetSeed(InSeed);
}
