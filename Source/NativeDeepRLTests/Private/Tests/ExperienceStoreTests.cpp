// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS
#include "Experience/RLExperienceStore.h"

#include <limits>

// Helpers live in a uniquely named namespace because the module compiles as a unity build.
namespace DeepRLExperienceTestHelpers
{
	/** Everything the independent reference remembers about one appended step. */
	struct FExpRefStep
	{
		TArray<float> Obs;
		TArray<float> Next;
		float Action = 0.0f;
		float Reward = 0.0f;
		bool bTerm = false;
		bool bTrunc = false;
		bool bCutAfter = false;
		int64 Episode = 0;
		int32 Index = 0;
	};

	/** What the reference expects of one n-step row. */
	struct FExpRefRow
	{
		float Return = 0.0f;
		float Discount = 0.0f;
		int32 Steps = 0;
		bool bTerm = false;
		TArray<float> Next;
	};

	TArray<float> MakeObs(FRandomStream& Random, int32 Size)
	{
		TArray<float> Values;
		Values.SetNumUninitialized(Size);
		for (float& Value : Values)
		{
			Value = Random.FRandRange(-1.0f, 1.0f);
		}
		return Values;
	}

	FRLExperienceLayout MakeLayout(int32 Capacity, int32 ObsSize, int32 NumActions = 4)
	{
		FRLExperienceLayout Layout;
		Layout.Capacity = Capacity;
		Layout.ObservationSize = ObsSize;
		Layout.ActionSize = 1;
		Layout.bDiscreteAction = true;
		Layout.DiscreteActionCount = NumActions;
		return Layout;
	}

	enum class EEndKind : uint8
	{
		Terminal,
		Truncated,
		ExplicitBoundary,
		/** No flag and no call: the next episode, if any, cuts it implicitly. */
		ImplicitCut,
		/** The episode stays running. Only valid for the last episode appended. */
		Open,
	};

	/** Appends one episode to the store and to the naive reference list. */
	bool AppendEpisode(FRLExperienceStore& Store, TArray<FExpRefStep>& Reference, FRandomStream& Random,
		int32 Length, EEndKind EndKind, int32 ObsSize, int32 NumActions, int64& InOutEpisodeCounter)
	{
		if (Reference.Num() > 0 && !Reference.Last().bTerm && !Reference.Last().bTrunc)
		{
			// The previous episode was left without a flag: this episode cuts it implicitly (unless an
			// explicit boundary already did).
			Reference.Last().bCutAfter = true;
		}
		TArray<float> Current = MakeObs(Random, ObsSize);
		FString Error;
		for (int32 Index = 0; Index < Length; ++Index)
		{
			FExpRefStep Step;
			Step.Obs = Current;
			Step.Next = MakeObs(Random, ObsSize);
			Step.Action = static_cast<float>(Random.RandRange(0, NumActions - 1));
			Step.Reward = Random.FRandRange(-1.0f, 1.0f);
			Step.Episode = InOutEpisodeCounter;
			Step.Index = Index;
			const bool bLast = Index == Length - 1;
			Step.bTerm = bLast && EndKind == EEndKind::Terminal;
			Step.bTrunc = bLast && EndKind == EEndKind::Truncated;
			FRLExperienceStepInput Input;
			Input.Observation = Step.Obs;
			Input.Action = MakeArrayView(&Step.Action, 1);
			Input.Reward = Step.Reward;
			Input.bTerminated = Step.bTerm;
			Input.bTruncated = Step.bTrunc;
			Input.NextObservation = Step.Next;
			if (!Store.AppendStep(Input, Error))
			{
				return false;
			}
			Current = Step.Next;
			Reference.Add(MoveTemp(Step));
		}
		if (EndKind == EEndKind::ExplicitBoundary)
		{
			Store.MarkBoundary();
			Reference.Last().bCutAfter = true;
		}
		++InOutEpisodeCounter;
		return true;
	}

	/**
	 * Naive n-step calculator over whole episodes kept in plain arrays. Returns false when the window of
	 * global step Global is not fully known yet. It does not share any code with the store.
	 */
	bool ReferenceRow(const TArray<FExpRefStep>& All, int32 Global, int32 EffectiveN, float Gamma, FExpRefRow& OutRow)
	{
		OutRow = FExpRefRow();
		float Discount = 1.0f;
		for (int32 K = 0; K < EffectiveN; ++K)
		{
			const int32 Position = Global + K;
			if (Position >= All.Num())
			{
				return false;
			}
			const FExpRefStep& Step = All[Position];
			OutRow.Return += Discount * Step.Reward;
			Discount *= Gamma;
			OutRow.Steps = K + 1;
			if (Step.bTerm)
			{
				OutRow.bTerm = true;
				OutRow.Next = Step.Next;
				break;
			}
			if (Step.bTrunc || Step.bCutAfter)
			{
				OutRow.Next = Step.Next;
				break;
			}
			if (K == EffectiveN - 1)
			{
				if (Position + 1 >= All.Num())
				{
					return false;
				}
				OutRow.Next = All[Position + 1].Obs;
			}
		}
		OutRow.Discount = OutRow.bTerm ? 0.0f : (OutRow.Steps == 1 ? Gamma : FMath::Pow(Gamma, static_cast<float>(OutRow.Steps)));
		return true;
	}

	int32 EffectiveHorizon(int32 Capacity, int32 NStep)
	{
		return FMath::Clamp(NStep, 1, FMath::Max(1, Capacity - 1));
	}

	/**
	 * Draws many batches and compares every row with the reference. Returns the number of distinct
	 * global steps sampled so the caller can check coverage.
	 */
	bool CompareWithReference(FAutomationTestBase& Test, FRLExperienceStore& Store, const TArray<FExpRefStep>& All,
		int32 NStep, float Gamma, int32 Draws, TSet<int32>& OutSampled)
	{
		const int32 Capacity = Store.GetCapacity();
		const int32 Retained = FMath::Min(All.Num(), Capacity);
		const int32 FirstGlobal = All.Num() - Retained;
		const int32 EffectiveN = EffectiveHorizon(Capacity, NStep);

		int32 ExpectedEligible = 0;
		TSet<int32> EligibleGlobals;
		for (int32 Global = FirstGlobal; Global < All.Num(); ++Global)
		{
			FExpRefRow Row;
			if (ReferenceRow(All, Global, EffectiveN, Gamma, Row))
			{
				++ExpectedEligible;
				EligibleGlobals.Add(Global);
			}
		}
		if (!Test.TestEqual(TEXT("Store and reference agree on the number of sampleable steps"),
			Store.CountSampleableSteps(NStep), ExpectedEligible))
		{
			return false;
		}
		if (ExpectedEligible == 0)
		{
			FRLExperienceBatch Batch;
			FString Error;
			return Test.TestFalse(TEXT("Sampling a store with nothing sampleable fails"), Store.SampleUniform(4, NStep, Gamma, Batch, Error));
		}

		FRLExperienceBatch Batch;
		FString Error;
		const int32 ObsSize = Store.GetLayout().ObservationSize;
		for (int32 Draw = 0; Draw < Draws; ++Draw)
		{
			if (!Test.TestTrue(TEXT("Uniform sampling succeeds"), Store.SampleUniform(8, NStep, Gamma, Batch, Error)))
			{
				return false;
			}
			for (int32 Row = 0; Row < Batch.BatchSize; ++Row)
			{
				const int32 Logical = Store.SlotToLogical(Batch.RowIds[Row]);
				const int32 Global = FirstGlobal + Logical;
				if (!Test.TestTrue(TEXT("Row id maps to a retained step"), Logical != INDEX_NONE)
					|| !Test.TestTrue(TEXT("Only sampleable steps are drawn"), EligibleGlobals.Contains(Global)))
				{
					return false;
				}
				OutSampled.Add(Global);
				FExpRefRow Expected;
				ReferenceRow(All, Global, EffectiveN, Gamma, Expected);
				const FExpRefStep& Step = All[Global];
				bool bSame = true;
				for (int32 I = 0; I < ObsSize; ++I)
				{
					bSame &= Batch.Observations[Row * ObsSize + I] == Step.Obs[I];
					bSame &= Batch.NextObservations[Row * ObsSize + I] == Expected.Next[I];
				}
				if (!Test.TestTrue(TEXT("Observation and bootstrap observation match the reference"), bSame)
					|| !Test.TestEqual(TEXT("Action matches"), Batch.Actions[Row], Step.Action)
					|| !Test.TestEqual(TEXT("n-step return matches the reference"), Batch.Rewards[Row], Expected.Return, 1.e-6f)
					|| !Test.TestEqual(TEXT("Effective discount matches the reference"), Batch.Discounts[Row], Expected.Discount, 1.e-6f)
					|| !Test.TestEqual(TEXT("Steps used match the reference"), Batch.StepsUsed[Row], Expected.Steps)
					|| !Test.TestEqual(TEXT("Termination matches the reference"), static_cast<int32>(Batch.Terminated[Row]), Expected.bTerm ? 1 : 0))
				{
					return false;
				}
			}
		}
		return true;
	}
}

// --- Layout ---------------------------------------------------------------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLExpLayoutValidation, "DeepRL.Experience.LayoutValidation",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLExpLayoutValidation::RunTest(const FString& Parameters)
{
	using namespace DeepRLExperienceTestHelpers;
	FString Error;
	TestTrue(TEXT("A plain discrete layout is valid"), MakeLayout(100, 4).Validate(Error));

	const auto ExpectRejected = [this](const TCHAR* What, const FRLExperienceLayout& Layout)
	{
		FString LayoutError;
		TestFalse(What, Layout.Validate(LayoutError));
		TestFalse(*FString::Printf(TEXT("%s reports a reason"), What), LayoutError.IsEmpty());
		FRLExperienceStore Store;
		FString InitError;
		TestFalse(*FString::Printf(TEXT("%s is refused by Initialize"), What), Store.Initialize(Layout, InitError));
		TestFalse(*FString::Printf(TEXT("%s leaves the store uninitialized"), What), Store.IsInitialized());
	};
	FRLExperienceLayout Bad = MakeLayout(0, 4);
	ExpectRejected(TEXT("Zero capacity"), Bad);
	Bad = MakeLayout(RLExperienceLimits::MaxCapacity + 1, 4);
	ExpectRejected(TEXT("Capacity above the maximum"), Bad);
	Bad = MakeLayout(10, 0);
	ExpectRejected(TEXT("Zero observation size"), Bad);
	Bad = MakeLayout(10, RLExperienceLimits::MaxObservationSize + 1);
	ExpectRejected(TEXT("Observation size above the maximum"), Bad);
	Bad = MakeLayout(10, 4);
	Bad.ActionSize = 2;
	ExpectRejected(TEXT("A discrete action of two floats"), Bad);
	Bad = MakeLayout(10, 4, 0);
	ExpectRejected(TEXT("A discrete layout without actions"), Bad);
	Bad = MakeLayout(10, 4);
	Bad.bDiscreteAction = false;
	Bad.ActionSize = 2;
	ExpectRejected(TEXT("A continuous layout that declares a discrete count"), Bad);
	Bad = MakeLayout(10, 4);
	Bad.ExtraChannelSizes = { 3, 0 };
	ExpectRejected(TEXT("An empty extra channel"), Bad);
	Bad = MakeLayout(10, 4);
	for (int32 I = 0; I <= RLExperienceLimits::MaxExtraChannels; ++I)
	{
		Bad.ExtraChannelSizes.Add(1);
	}
	ExpectRejected(TEXT("Too many extra channels"), Bad);
	Bad = MakeLayout(10, 4);
	Bad.ExtraChannelSizes = { RLExperienceLimits::MaxExtraChannelSize + 1 };
	ExpectRejected(TEXT("An oversized extra channel"), Bad);

	// A failed Initialize keeps the previous state of an initialized store.
	FRLExperienceStore Store;
	TestTrue(TEXT("Store initializes"), Store.Initialize(MakeLayout(10, 4), Error));
	TestFalse(TEXT("A bad layout is refused"), Store.Initialize(MakeLayout(0, 4), Error));
	TestTrue(TEXT("The store keeps its previous layout after a refused Initialize"), Store.IsInitialized() && Store.GetCapacity() == 10);

	// Checked arithmetic: the documented memory figures for an image layout.
	FRLExperienceLayout Image = MakeLayout(100000, 84 * 84 * 4);
	TestTrue(TEXT("The image layout is valid"), Image.Validate(Error));
	const int64 FloatBytes = Image.EstimateColumnBytes(100000);
	TestTrue(TEXT("100000 float image steps cost about 11.3 GB once (22.6 GB if stored twice)"),
		FloatBytes > 11000000000LL && FloatBytes < 11600000000LL);
	Image.ObservationStorage = ERLObservationStorage::UInt8Unit;
	const int64 ByteBytes = Image.EstimateColumnBytes(100000);
	TestTrue(TEXT("UInt8Unit storage is a quarter of the observation cost"),
		ByteBytes > 2800000000LL && ByteBytes < 3000000000LL);
	TestEqual(TEXT("A negative step count is refused"), Image.EstimateColumnBytes(-1), static_cast<int64>(INDEX_NONE));
	return true;
}

// --- Lazy allocation --------------------------------------------------------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLExpLazyAllocation, "DeepRL.Experience.LazyAllocation",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLExpLazyAllocation::RunTest(const FString& Parameters)
{
	using namespace DeepRLExperienceTestHelpers;
	FRLExperienceStore Store;
	FString Error;
	if (!TestTrue(TEXT("A million-step layout initializes"), Store.Initialize(MakeLayout(1000000, 198), Error)))
	{
		return false;
	}
	TestTrue(TEXT("Nothing near the full capacity is allocated at initialization"), Store.GetAllocatedBytes() < 1024);
	FRandomStream Random(5);
	TArray<FExpRefStep> Reference;
	int64 Episodes = 0;
	AppendEpisode(Store, Reference, Random, 50, EEndKind::Terminal, 198, 4, Episodes);
	const int64 AfterFifty = Store.GetAllocatedBytes();
	TestTrue(TEXT("Fifty steps allocate far less than a thousand steps would"), AfterFifty > 0 && AfterFifty < 4 * 1024 * 1024);
	TestFalse(TEXT("The priority tree does not exist unless prioritized replay is used"), Store.IsPriorityTreeAllocated());
	TestEqual(TEXT("Fifty steps are stored"), Store.GetCount(), 50);
	return true;
}

// --- Append rules ---------------------------------------------------------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLExpAppendValidation, "DeepRL.Experience.AppendValidation",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLExpAppendValidation::RunTest(const FString& Parameters)
{
	using namespace DeepRLExperienceTestHelpers;
	FRLExperienceLayout Layout = MakeLayout(16, 3, 4);
	Layout.ExtraChannelSizes = { 2, 1 };
	FRLExperienceStore Store;
	FString Error;
	if (!TestTrue(TEXT("Store initializes"), Store.Initialize(Layout, Error)))
	{
		return false;
	}
	const TArray<float> Obs = { 0.1f, 0.2f, 0.3f };
	const TArray<float> Next = { 0.4f, 0.5f, 0.6f };
	const TArray<float> Extras = { 1.f, 2.f, 3.f };
	float ActionValue = 1.0f;
	const auto MakeInput = [&]() {
		FRLExperienceStepInput Input;
		Input.Observation = Obs;
		Input.Action = MakeArrayView(&ActionValue, 1);
		Input.Reward = 0.5f;
		Input.NextObservation = Next;
		Input.Extras = Extras;
		return Input;
	};
	TestTrue(TEXT("A valid step is accepted"), Store.AppendStep(MakeInput(), Error));
	TestEqual(TEXT("One step is stored"), Store.GetCount(), 1);

	const auto ExpectRejected = [&](const TCHAR* What, const FRLExperienceStepInput& Input)
	{
		const int32 Before = Store.GetCount();
		FString StepError;
		TestFalse(What, Store.AppendStep(Input, StepError));
		TestFalse(*FString::Printf(TEXT("%s reports a reason"), What), StepError.IsEmpty());
		TestEqual(*FString::Printf(TEXT("%s stores nothing"), What), Store.GetCount(), Before);
	};

	const TArray<float> ShortObs = { 0.1f, 0.2f };
	FRLExperienceStepInput Input = MakeInput();
	Input.Observation = ShortObs;
	ExpectRejected(TEXT("A short observation"), Input);
	Input = MakeInput();
	Input.NextObservation = ShortObs;
	ExpectRejected(TEXT("A short next observation"), Input);
	Input = MakeInput();
	Input.NextObservation = TConstArrayView<float>();
	ExpectRejected(TEXT("A missing next observation"), Input);
	Input = MakeInput();
	Input.Extras = MakeArrayView(Extras.GetData(), 2);
	ExpectRejected(TEXT("Short extras"), Input);

	const TArray<float> NanObs = { 0.1f, std::numeric_limits<float>::quiet_NaN(), 0.3f };
	Input = MakeInput();
	Input.Observation = NanObs;
	ExpectRejected(TEXT("A NaN observation"), Input);
	const TArray<float> InfNext = { 0.4f, std::numeric_limits<float>::infinity(), 0.6f };
	Input = MakeInput();
	Input.NextObservation = InfNext;
	ExpectRejected(TEXT("An infinite next observation"), Input);
	Input = MakeInput();
	Input.Reward = std::numeric_limits<float>::quiet_NaN();
	ExpectRejected(TEXT("A NaN reward"), Input);
	const TArray<float> NanExtras = { 1.f, std::numeric_limits<float>::quiet_NaN(), 3.f };
	Input = MakeInput();
	Input.Extras = NanExtras;
	ExpectRejected(TEXT("A NaN extra"), Input);

	for (const float BadAction : { -1.0f, 4.0f, 1.5f, 100.0f, std::numeric_limits<float>::quiet_NaN() })
	{
		ActionValue = BadAction;
		ExpectRejected(*FString::Printf(TEXT("Discrete action %g"), BadAction), MakeInput());
	}
	ActionValue = 3.0f;
	TestTrue(TEXT("The largest valid discrete action is accepted"), Store.AppendStep(MakeInput(), Error));

	// A layout that does not track the next observation refuses one.
	FRLExperienceLayout Ordered = MakeLayout(8, 3, 4);
	Ordered.bTracksNextObservation = false;
	FRLExperienceStore OrderedStore;
	TestTrue(TEXT("Ordered store initializes"), OrderedStore.Initialize(Ordered, Error));
	ActionValue = 0.0f;
	FRLExperienceStepInput OrderedInput;
	OrderedInput.Observation = Obs;
	OrderedInput.Action = MakeArrayView(&ActionValue, 1);
	TestTrue(TEXT("A step without next observation is accepted when it is not tracked"), OrderedStore.AppendStep(OrderedInput, Error));
	OrderedInput.NextObservation = Next;
	TestFalse(TEXT("A next observation is refused when it is not tracked"), OrderedStore.AppendStep(OrderedInput, Error));
	FRLExperienceBatch Batch;
	TestFalse(TEXT("An untracked store cannot be sampled for training rows"), OrderedStore.SampleUniform(1, 1, 0.9f, Batch, Error));
	return true;
}

// --- Episode bookkeeping --------------------------------------------------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLExpEpisodeBookkeeping, "DeepRL.Experience.EpisodeBookkeeping",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLExpEpisodeBookkeeping::RunTest(const FString& Parameters)
{
	using namespace DeepRLExperienceTestHelpers;
	FRLExperienceStore Store;
	FString Error;
	Store.Initialize(MakeLayout(64, 2), Error);
	FRandomStream Random(11);
	TArray<FExpRefStep> Reference;
	int64 Episodes = 0;

	// Episode 0: continuous, ends in a termination.
	AppendEpisode(Store, Reference, Random, 3, EEndKind::Terminal, 2, 4, Episodes);
	// Episode 1: truncated by a time limit.
	AppendEpisode(Store, Reference, Random, 2, EEndKind::Truncated, 2, 4, Episodes);
	// Episode 2: cut by an explicit boundary.
	AppendEpisode(Store, Reference, Random, 2, EEndKind::ExplicitBoundary, 2, 4, Episodes);
	// Episode 3: left without a flag, cut implicitly by episode 4.
	AppendEpisode(Store, Reference, Random, 2, EEndKind::ImplicitCut, 2, 4, Episodes);
	AppendEpisode(Store, Reference, Random, 2, EEndKind::Open, 2, 4, Episodes);

	TestEqual(TEXT("Every step is stored"), Store.GetCount(), 11);
	const uint8 Expected[11] = {
		0, 0, RLExperienceFlags::Terminated,
		0, RLExperienceFlags::Truncated,
		0, RLExperienceFlags::Boundary,
		0, RLExperienceFlags::Boundary,
		0, 0 };
	const int32 ExpectedStepIndex[11] = { 0, 1, 2, 0, 1, 0, 1, 0, 1, 0, 1 };
	const int64 ExpectedEpisode[11] = { 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4 };
	for (int32 Logical = 0; Logical < 11; ++Logical)
	{
		FRLExperienceStepInfo Info;
		if (!TestTrue(TEXT("Step info exists"), Store.GetStepInfo(Logical, Info)))
		{
			return false;
		}
		TestEqual(*FString::Printf(TEXT("Flags of step %d"), Logical), static_cast<int32>(Info.Flags), static_cast<int32>(Expected[Logical]));
		TestEqual(*FString::Printf(TEXT("Step index of step %d"), Logical), Info.StepIndex, ExpectedStepIndex[Logical]);
		TestEqual(*FString::Printf(TEXT("Episode id of step %d"), Logical), Info.EpisodeId, ExpectedEpisode[Logical]);
	}
	TestTrue(TEXT("The newest episode is still running"), Store.IsEpisodeOpen());
	TestEqual(TEXT("The next episode receives the next id"), Store.GetNextEpisodeId(), static_cast<int64>(5));

	// The implicit boundary kept the final observation of the cut step.
	TArray<float> Next;
	if (TestTrue(TEXT("The cut step still knows its next observation"), Store.CopyNextObservation(8, Next)))
	{
		TestTrue(TEXT("It is the observation the caller supplied"), Next == Reference[8].Next);
	}
	TestTrue(TEXT("A step inside an episode reads its successor from the next step"),
		Store.CopyNextObservation(0, Next) && Next == Reference[1].Obs);
	TestFalse(TEXT("The newest step of a running episode has no successor yet"), Store.CopyNextObservation(10, Next));

	TestTrue(TEXT("MarkBoundary ends the running episode"), Store.MarkBoundary());
	TestFalse(TEXT("MarkBoundary is idempotent"), Store.MarkBoundary());
	TestFalse(TEXT("No episode is running afterwards"), Store.IsEpisodeOpen());
	FRLExperienceStepInfo Info;
	Store.GetStepInfo(10, Info);
	TestEqual(TEXT("The newest step carries the boundary flag"), static_cast<int32>(Info.Flags), static_cast<int32>(RLExperienceFlags::Boundary));
	TestTrue(TEXT("Its next observation is now final and readable"), Store.CopyNextObservation(10, Next) && Next == Reference[10].Next);

	// A new step after a boundary starts a new episode at index 0, even when it continues the values.
	FRLExperienceStepInput Input;
	float ActionValue = 0.0f;
	Input.Observation = Reference[10].Next;
	Input.Action = MakeArrayView(&ActionValue, 1);
	Input.NextObservation = Reference[10].Next;
	TestTrue(TEXT("A step after a boundary is accepted"), Store.AppendStep(Input, Error));
	Store.GetStepInfo(11, Info);
	TestEqual(TEXT("It opens a new episode"), Info.EpisodeId, static_cast<int64>(5));
	TestEqual(TEXT("At step index zero"), Info.StepIndex, 0);

	// Overwriting frees the side table: bytes stay flat once the ring is full.
	FRLExperienceStore Small;
	Small.Initialize(MakeLayout(8, 2), Error);
	TArray<FExpRefStep> SmallReference;
	int64 SmallEpisodes = 0;
	for (int32 Round = 0; Round < 20; ++Round)
	{
		AppendEpisode(Small, SmallReference, Random, 2, EEndKind::Terminal, 2, 4, SmallEpisodes);
	}
	const int64 FullBytes = Small.GetAllocatedBytes();
	for (int32 Round = 0; Round < 200; ++Round)
	{
		AppendEpisode(Small, SmallReference, Random, 2, EEndKind::Terminal, 2, 4, SmallEpisodes);
	}
	TestEqual(TEXT("Allocated bytes stay flat while old final observations are freed"), Small.GetAllocatedBytes(), FullBytes);
	TestEqual(TEXT("The ring never holds more than its capacity"), Small.GetCount(), 8);
	TestEqual(TEXT("Every append is counted"), Small.GetTotalAppended(), static_cast<int64>(440));

	// A slot reused by a step that does not end its episode must not keep the old final observation.
	AppendEpisode(Small, SmallReference, Random, 16, EEndKind::Open, 2, 4, SmallEpisodes);
	FRLExperienceStore OnlyOpen;
	OnlyOpen.Initialize(MakeLayout(8, 2), Error);
	TArray<FExpRefStep> OnlyOpenReference;
	int64 OnlyOpenEpisodes = 0;
	AppendEpisode(OnlyOpen, OnlyOpenReference, Random, 16, EEndKind::Open, 2, 4, OnlyOpenEpisodes);
	TestEqual(TEXT("Overwriting final-observation slots with running steps frees every old final observation"),
		Small.GetAllocatedBytes(), OnlyOpen.GetAllocatedBytes());
	return true;
}

// --- Sampleable rule ------------------------------------------------------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLExpSampleableRule, "DeepRL.Experience.SampleableRule",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLExpSampleableRule::RunTest(const FString& Parameters)
{
	using namespace DeepRLExperienceTestHelpers;
	FString Error;
	FRandomStream Random(21);

	// The tail of a running episode waits.
	{
		FRLExperienceStore Store;
		Store.Initialize(MakeLayout(64, 2), Error);
		TArray<FExpRefStep> Reference;
		int64 Episodes = 0;
		AppendEpisode(Store, Reference, Random, 5, EEndKind::Open, 2, 4, Episodes);
		TestEqual(TEXT("Five running steps are stored"), Store.GetCount(), 5);
		TestEqual(TEXT("One-step: the newest step waits for its successor"), Store.CountSampleableSteps(1), 4);
		TestEqual(TEXT("Three-step: the newest three wait"), Store.CountSampleableSteps(3), 2);
		TestEqual(TEXT("Five-step: nothing is known yet"), Store.CountSampleableSteps(5), 0);
		FRLExperienceBatch Batch;
		TestFalse(TEXT("Sampling nothing fails with a message"), Store.SampleUniform(2, 5, 0.9f, Batch, Error) || Error.IsEmpty());
		// The step that closes the episode releases everything.
		FRLExperienceStepInput Input;
		float ActionValue = 0.0f;
		Input.Observation = Reference.Last().Next;
		Input.Action = MakeArrayView(&ActionValue, 1);
		Input.NextObservation = Reference.Last().Next;
		Input.bTerminated = true;
		TestTrue(TEXT("The closing step is accepted"), Store.AppendStep(Input, Error));
		TestEqual(TEXT("After a termination every step is sampleable for every horizon"), Store.CountSampleableSteps(5), 6);
		TestEqual(TEXT("And for a long horizon too"), Store.CountSampleableSteps(100), 6);
	}

	// One-step episodes: every step ends its episode and is sampleable at once.
	{
		FRLExperienceStore Store;
		Store.Initialize(MakeLayout(16, 2), Error);
		TArray<FExpRefStep> Reference;
		int64 Episodes = 0;
		for (int32 Index = 0; Index < 6; ++Index)
		{
			AppendEpisode(Store, Reference, Random, 1, Index % 2 == 0 ? EEndKind::Terminal : EEndKind::Truncated, 2, 4, Episodes);
		}
		TestEqual(TEXT("Every one-step episode is sampleable"), Store.CountSampleableSteps(3), 6);
		TSet<int32> Sampled;
		CompareWithReference(*this, Store, Reference, 3, 0.9f, 50, Sampled);
		TestEqual(TEXT("Every one-step episode is eventually drawn"), Sampled.Num(), 6);
	}

	// A flagged step releases its window even when n is larger.
	{
		FRLExperienceStore Store;
		Store.Initialize(MakeLayout(64, 2), Error);
		TArray<FExpRefStep> Reference;
		int64 Episodes = 0;
		AppendEpisode(Store, Reference, Random, 4, EEndKind::Open, 2, 4, Episodes);
		TestEqual(TEXT("Before the boundary, nothing is known for n = 8"), Store.CountSampleableSteps(8), 0);
		Store.MarkBoundary();
		TestEqual(TEXT("After the boundary every window is known"), Store.CountSampleableSteps(8), 4);
	}
	return true;
}

// --- n-step against the independent reference -----------------------------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLExpNStepReference, "DeepRL.Experience.NStepMatchesReference",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLExpNStepReference::RunTest(const FString& Parameters)
{
	using namespace DeepRLExperienceTestHelpers;
	FString Error;
	const int32 Horizons[] = { 1, 2, 3, 4, 5, 8 };
	for (int32 Scenario = 0; Scenario < 24; ++Scenario)
	{
		FRandomStream Random(1000 + Scenario);
		const int32 ObsSize = 1 + Random.RandRange(0, 3);
		const int32 Capacity = Scenario % 3 == 0 ? Random.RandRange(2, 6) : Random.RandRange(8, 40);
		const float Gamma = 0.5f + 0.49f * Random.FRand();
		FRLExperienceStore Store;
		if (!TestTrue(TEXT("Store initializes"), Store.Initialize(MakeLayout(Capacity, ObsSize), Error)))
		{
			return false;
		}
		Store.SetSeed(77 + Scenario);
		TArray<FExpRefStep> Reference;
		int64 Episodes = 0;
		const int32 EpisodeCount = Random.RandRange(3, 14);
		for (int32 Episode = 0; Episode < EpisodeCount; ++Episode)
		{
			const bool bLastEpisode = Episode == EpisodeCount - 1;
			EEndKind Kind;
			switch (Random.RandRange(0, bLastEpisode ? 4 : 3))
			{
			case 0: Kind = EEndKind::Terminal; break;
			case 1: Kind = EEndKind::Truncated; break;
			case 2: Kind = EEndKind::ExplicitBoundary; break;
			case 3: Kind = EEndKind::ImplicitCut; break;
			default: Kind = EEndKind::Open; break;
			}
			if (!AppendEpisode(Store, Reference, Random, Random.RandRange(1, 12), Kind, ObsSize, 4, Episodes))
			{
				return TestTrue(TEXT("Every generated step is accepted"), false);
			}
		}
		for (const int32 Horizon : Horizons)
		{
			TSet<int32> Sampled;
			if (!CompareWithReference(*this, Store, Reference, Horizon, Gamma, 120, Sampled))
			{
				AddError(FString::Printf(TEXT("Scenario %d, capacity %d, n = %d failed"), Scenario, Capacity, Horizon));
				return false;
			}
			// Coverage: with this many draws every sampleable step of these small stores appears.
			const int32 Eligible = Store.CountSampleableSteps(Horizon);
			if (!TestEqual(TEXT("Every sampleable step is drawn at least once"), Sampled.Num(), Eligible))
			{
				AddError(FString::Printf(TEXT("Scenario %d, capacity %d, n = %d coverage"), Scenario, Capacity, Horizon));
				return false;
			}
		}
	}
	return true;
}

// --- Capacity smaller than n, and an episode across the wrap point -------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLExpCapacitySmallerThanN, "DeepRL.Experience.CapacitySmallerThanN",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLExpCapacitySmallerThanN::RunTest(const FString& Parameters)
{
	using namespace DeepRLExperienceTestHelpers;
	FString Error;
	FRandomStream Random(31);
	FRLExperienceStore Store;
	Store.Initialize(MakeLayout(3, 2), Error);
	Store.SetSeed(9);
	TArray<FExpRefStep> Reference;
	int64 Episodes = 0;
	// A long running episode: a full window needs n + 1 steps, so only n = capacity - 1 can ever be full.
	AppendEpisode(Store, Reference, Random, 10, EEndKind::Open, 2, 4, Episodes);
	TestEqual(TEXT("n is clamped to capacity - 1, leaving one sampleable step"), Store.CountSampleableSteps(5), 1);
	TestEqual(TEXT("n = 1 leaves two"), Store.CountSampleableSteps(1), 2);
	TSet<int32> Sampled;
	TestTrue(TEXT("The clamped window matches the reference"), CompareWithReference(*this, Store, Reference, 5, 0.9f, 20, Sampled));
	FRLExperienceBatch Batch;
	TestTrue(TEXT("Sampling works"), Store.SampleUniform(4, 5, 0.9f, Batch, Error));
	for (const int32 Steps : Batch.StepsUsed)
	{
		TestEqual(TEXT("Rows use at most capacity - 1 steps"), Steps, 2);
	}

	// Capacity one: only a step that ends its episode can be sampled.
	FRLExperienceStore One;
	One.Initialize(MakeLayout(1, 2), Error);
	TArray<FExpRefStep> OneReference;
	int64 OneEpisodes = 0;
	AppendEpisode(One, OneReference, Random, 3, EEndKind::Open, 2, 4, OneEpisodes);
	TestEqual(TEXT("A running step cannot be sampled with capacity one"), One.CountSampleableSteps(1), 0);
	One.MarkBoundary();
	OneReference.Last().bCutAfter = true; // the reference learns about the explicit boundary too
	TestEqual(TEXT("A closed step can"), One.CountSampleableSteps(1), 1);
	TSet<int32> OneSampled;
	TestTrue(TEXT("It matches the reference"), CompareWithReference(*this, One, OneReference, 4, 0.9f, 10, OneSampled));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLExpWrapStraddlingEpisode, "DeepRL.Experience.EpisodeAcrossWrapPoint",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLExpWrapStraddlingEpisode::RunTest(const FString& Parameters)
{
	using namespace DeepRLExperienceTestHelpers;
	FString Error;
	FRandomStream Random(41);
	FRLExperienceStore Store;
	Store.Initialize(MakeLayout(6, 3), Error);
	Store.SetSeed(3);
	TArray<FExpRefStep> Reference;
	int64 Episodes = 0;
	// Twenty steps in one episode: the ring wraps several times inside it.
	AppendEpisode(Store, Reference, Random, 20, EEndKind::Terminal, 3, 4, Episodes);
	TestEqual(TEXT("Only the capacity is retained"), Store.GetCount(), 6);
	FRLExperienceStepInfo Oldest;
	Store.GetStepInfo(0, Oldest);
	TestEqual(TEXT("The oldest retained step is step 14 of the episode"), Oldest.StepIndex, 14);
	FRLExperienceStepInfo Newest;
	Store.GetStepInfo(5, Newest);
	TestEqual(TEXT("The newest step is step 19"), Newest.StepIndex, 19);
	TestEqual(TEXT("They share one episode id"), Oldest.EpisodeId, Newest.EpisodeId);
	TestTrue(TEXT("The ring head is not at slot zero, so the episode straddles the wrap point"), Oldest.Slot != 0);
	for (const int32 Horizon : { 1, 3, 5 })
	{
		TSet<int32> Sampled;
		TestTrue(TEXT("Windows across the wrap point match the reference"),
			CompareWithReference(*this, Store, Reference, Horizon, 0.95f, 40, Sampled));
		TestEqual(TEXT("Every retained step is sampleable after the termination"), Store.CountSampleableSteps(Horizon), 6);
	}

	// An episode that keeps running across the wrap: the final observation of the cut stays correct.
	FRLExperienceStore Second;
	Second.Initialize(MakeLayout(5, 2), Error);
	Second.SetSeed(4);
	TArray<FExpRefStep> SecondReference;
	int64 SecondEpisodes = 0;
	AppendEpisode(Second, SecondReference, Random, 7, EEndKind::ExplicitBoundary, 2, 4, SecondEpisodes);
	AppendEpisode(Second, SecondReference, Random, 4, EEndKind::Terminal, 2, 4, SecondEpisodes);
	TSet<int32> Sampled;
	TestTrue(TEXT("Two episodes around the wrap point match the reference"),
		CompareWithReference(*this, Second, SecondReference, 3, 0.9f, 60, Sampled));
	return true;
}

// --- UInt8Unit ------------------------------------------------------------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLExpUInt8Unit, "DeepRL.Experience.UInt8UnitStorage",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLExpUInt8Unit::RunTest(const FString& Parameters)
{
	using namespace DeepRLExperienceTestHelpers;
	FString Error;
	FRLExperienceLayout Layout = MakeLayout(32, 6);
	Layout.ObservationStorage = ERLObservationStorage::UInt8Unit;
	FRLExperienceStore Store;
	if (!TestTrue(TEXT("A UInt8Unit store initializes"), Store.Initialize(Layout, Error)))
	{
		return false;
	}
	Store.SetSeed(1);

	FRandomStream Random(51);
	float ActionValue = 2.0f;
	TArray<TArray<float>> Observations;
	for (int32 Step = 0; Step < 12; ++Step)
	{
		TArray<float> Obs;
		for (int32 I = 0; I < 6; ++I)
		{
			Obs.Add(Random.FRand());
		}
		Observations.Add(Obs);
	}
	for (int32 Step = 0; Step < 11; ++Step)
	{
		FRLExperienceStepInput Input;
		Input.Observation = Observations[Step];
		Input.Action = MakeArrayView(&ActionValue, 1);
		Input.NextObservation = Observations[Step + 1];
		Input.bTerminated = Step == 10;
		TestTrue(TEXT("A unit-range step is accepted"), Store.AppendStep(Input, Error));
	}

	// Round trip: at most half a quantization step (1/255) of error.
	const float Bound = 0.5f / 255.0f + 1.e-6f;
	for (int32 Step = 0; Step < 11; ++Step)
	{
		TArray<float> Read;
		Store.CopyObservation(Step, Read);
		for (int32 I = 0; I < 6; ++I)
		{
			if (!TestTrue(TEXT("The observation round-trips within half a quantization step"), FMath::Abs(Read[I] - Observations[Step][I]) <= Bound))
			{
				return false;
			}
		}
		Store.CopyNextObservation(Step, Read);
		for (int32 I = 0; I < 6; ++I)
		{
			if (!TestTrue(TEXT("The successor round-trips within half a quantization step"), FMath::Abs(Read[I] - Observations[Step + 1][I]) <= Bound))
			{
				return false;
			}
		}
	}
	// Exact multiples of 1/255 are exact.
	TArray<float> Exact;
	for (int32 I = 0; I < 6; ++I)
	{
		Exact.Add(static_cast<float>(I * 51) / 255.0f);
	}
	FRLExperienceStore ExactStore;
	ExactStore.Initialize(Layout, Error);
	FRLExperienceStepInput ExactInput;
	ExactInput.Observation = Exact;
	ExactInput.Action = MakeArrayView(&ActionValue, 1);
	ExactInput.NextObservation = Exact;
	ExactInput.bTerminated = true;
	ExactStore.AppendStep(ExactInput, Error);
	TArray<float> ExactRead;
	ExactStore.CopyObservation(0, ExactRead);
	for (int32 I = 0; I < 6; ++I)
	{
		TestEqual(TEXT("A multiple of 1/255 is stored exactly"), ExactRead[I], Exact[I], 1.e-6f);
	}

	// Sampled rows carry the dequantized values, within the bound.
	FRLExperienceBatch Batch;
	TestTrue(TEXT("Sampling works on quantized storage"), Store.SampleUniform(16, 1, 0.9f, Batch, Error));
	for (const float Value : Batch.Observations)
	{
		TestTrue(TEXT("Sampled values stay in [0, 1]"), Value >= 0.0f && Value <= 1.0f);
	}

	// Values outside [0, 1] are refused, observation or next observation.
	const auto ExpectRefused = [&](const TCHAR* What, const TArray<float>& Obs, const TArray<float>& Next)
	{
		FRLExperienceStepInput Input;
		Input.Observation = Obs;
		Input.Action = MakeArrayView(&ActionValue, 1);
		Input.NextObservation = Next;
		const int32 Before = Store.GetCount();
		FString StepError;
		TestFalse(What, Store.AppendStep(Input, StepError));
		TestEqual(*FString::Printf(TEXT("%s stores nothing"), What), Store.GetCount(), Before);
	};
	TArray<float> Above = Observations[0];
	Above[2] = 1.01f;
	TArray<float> Below = Observations[0];
	Below[4] = -0.01f;
	ExpectRefused(TEXT("An observation above 1"), Above, Observations[1]);
	ExpectRefused(TEXT("An observation below 0"), Below, Observations[1]);
	ExpectRefused(TEXT("A next observation above 1"), Observations[0], Above);
	return true;
}

// --- Seeded stream ---------------------------------------------------------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLExpSeededStream, "DeepRL.Experience.SeededStream",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLExpSeededStream::RunTest(const FString& Parameters)
{
	using namespace DeepRLExperienceTestHelpers;
	FString Error;
	const auto Build = [&](FRLExperienceStore& Store, int32 StoreSeed)
	{
		Store.Initialize(MakeLayout(200, 3), Error);
		Store.SetSeed(StoreSeed);
		FRandomStream Data(99);
		TArray<FExpRefStep> Reference;
		int64 Episodes = 0;
		AppendEpisode(Store, Reference, Data, 150, EEndKind::Terminal, 3, 4, Episodes);
	};
	FRLExperienceStore A, B, C;
	Build(A, 123);
	Build(B, 123);
	Build(C, 124);
	FRLExperienceBatch BatchA, BatchB, BatchC;
	TestTrue(TEXT("A samples"), A.SampleUniform(64, 3, 0.9f, BatchA, Error));
	TestTrue(TEXT("B samples"), B.SampleUniform(64, 3, 0.9f, BatchB, Error));
	TestTrue(TEXT("C samples"), C.SampleUniform(64, 3, 0.9f, BatchC, Error));
	TestTrue(TEXT("The same seed draws the same rows"), BatchA.RowIds == BatchB.RowIds && BatchA.Rewards == BatchB.Rewards);
	TestTrue(TEXT("A different seed draws different rows"), BatchA.RowIds != BatchC.RowIds);
	TestTrue(TEXT("The stream is consumed: a second batch differs from the first"), [&]()
	{
		FRLExperienceBatch Second;
		A.SampleUniform(64, 3, 0.9f, Second, Error);
		return Second.RowIds != BatchA.RowIds;
	}());
	TestTrue(TEXT("Reseeding restores the sequence"), [&]()
	{
		A.SetSeed(123);
		FRLExperienceBatch Again;
		A.SampleUniform(64, 3, 0.9f, Again, Error);
		return Again.RowIds == BatchB.RowIds;
	}());
	return true;
}


// --- Prioritized replay against a naive implementation ----------------------------------------------

namespace DeepRLExperienceTestHelpers
{
	/** Naive model of the PER bookkeeping: one alpha-applied leaf per ring slot, plain arrays and loops. */
	struct FNaivePriorities
	{
		int32 Capacity = 0;
		int32 Count = 0;
		float Alpha = 0.6f;
		float MaxRaw = 1.0f;
		TArray<float> Leaf;

		explicit FNaivePriorities(int32 InCapacity)
			: Capacity(InCapacity)
		{
			Leaf.SetNumZeroed(InCapacity);
		}

		void OnAppend(int32 Slot)
		{
			Leaf[Slot] = FMath::Pow(MaxRaw, Alpha);
			Count = FMath::Min(Count + 1, Capacity);
		}

		void Update(int32 Slot, float TdError)
		{
			if (Slot < 0 || Slot >= Count)
			{
				return;
			}
			const float Raw = FMath::IsFinite(TdError) ? FMath::Abs(TdError) + 0.01f : 0.01f;
			MaxRaw = FMath::Max(MaxRaw, Raw);
			Leaf[Slot] = FMath::Pow(Raw, Alpha);
		}

		void SetAlpha(float NewAlpha)
		{
			NewAlpha = FMath::Clamp(NewAlpha, 0.0f, 1.0f);
			if (NewAlpha == Alpha)
			{
				return;
			}
			Alpha = NewAlpha;
			for (int32 Slot = 0; Slot < Capacity; ++Slot)
			{
				Leaf[Slot] = Slot < Count ? FMath::Pow(MaxRaw, Alpha) : 0.0f;
			}
		}
	};

	/** Appends steps that each end their own one-step episode, so every step is sampleable. */
	void AppendClosedSteps(FRLExperienceStore& Store, FNaivePriorities* Naive, FRandomStream& Random, int32 Steps, int32 ObsSize)
	{
		FString Error;
		for (int32 I = 0; I < Steps; ++I)
		{
			const TArray<float> Obs = MakeObs(Random, ObsSize);
			float ActionValue = static_cast<float>(Random.RandRange(0, 3));
			FRLExperienceStepInput Input;
			Input.Observation = Obs;
			Input.Action = MakeArrayView(&ActionValue, 1);
			Input.NextObservation = Obs;
			Input.bTerminated = true;
			const int64 Before = Store.GetTotalAppended();
			Store.AppendStep(Input, Error);
			if (Naive)
			{
				Naive->OnAppend(static_cast<int32>(Before % Store.GetCapacity()));
			}
		}
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLExpPrioritizedNaive, "DeepRL.Experience.PrioritizedMatchesNaiveReference",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLExpPrioritizedNaive::RunTest(const FString& Parameters)
{
	using namespace DeepRLExperienceTestHelpers;
	FString Error;
	for (const int32 Capacity : { 32, 20 })
	{
		FRLExperienceStore Store;
		Store.Initialize(MakeLayout(Capacity, 2), Error);
		Store.SetSeed(5);
		FRandomStream Random(61 + Capacity);
		FNaivePriorities Naive(Capacity);
		AppendClosedSteps(Store, &Naive, Random, Capacity + 7, 2); // wraps the ring
		TestFalse(TEXT("The sum tree is not allocated before prioritized replay is used"), Store.IsPriorityTreeAllocated());
		const int64 BytesWithoutTree = Store.GetAllocatedBytes();

		Store.SetPriorityAlpha(0.6f);
		FRLExperienceBatch Batch;
		if (!TestTrue(TEXT("Prioritized sampling works"), Store.SamplePrioritized(8, 1, 0.9f, 0.4f, Batch, Error)))
		{
			return false;
		}
		TestTrue(TEXT("The first prioritized sample allocates the tree"), Store.IsPriorityTreeAllocated());
		TestEqual(TEXT("The tree costs two floats per slot of capacity"), Store.GetAllocatedBytes() - BytesWithoutTree,
			static_cast<int64>(2 * Capacity * sizeof(float)));
		for (int32 Slot = 0; Slot < Capacity; ++Slot)
		{
			TestEqual(TEXT("Existing steps start with the uniform priority"), Store.GetSlotPriority(Slot), Naive.Leaf[Slot]);
		}

		// Random priority updates, including invalid ids and a non-finite error.
		TArray<int32> Ids;
		TArray<float> Errors;
		for (int32 I = 0; I < 12; ++I)
		{
			Ids.Add(Random.RandRange(0, Capacity - 1));
			Errors.Add(Random.FRandRange(-3.0f, 3.0f));
		}
		Ids.Add(-1);
		Errors.Add(1.0f);
		Ids.Add(Capacity + 4);
		Errors.Add(1.0f);
		Ids.Add(0);
		Errors.Add(std::numeric_limits<float>::quiet_NaN());
		Store.UpdatePriorities(Ids, Errors);
		for (int32 I = 0; I < Ids.Num(); ++I)
		{
			Naive.Update(Ids[I], Errors[I]);
		}
		for (int32 Slot = 0; Slot < Capacity; ++Slot)
		{
			TestEqual(TEXT("Priority is (|td| + 0.01)^alpha"), Store.GetSlotPriority(Slot), Naive.Leaf[Slot]);
		}

		// New steps take the maximum raw priority seen so far.
		AppendClosedSteps(Store, &Naive, Random, 3, 2);
		for (int32 Slot = 0; Slot < Capacity; ++Slot)
		{
			TestEqual(TEXT("A new step receives the maximum raw priority"), Store.GetSlotPriority(Slot), Naive.Leaf[Slot]);
		}

		// Sampling frequencies follow the priorities, and weights follow (N * P)^-beta / max.
		const float Beta = 0.5f;
		double Total = 0.0;
		for (const float Leaf : Naive.Leaf)
		{
			Total += Leaf;
		}
		TArray<int32> Counts;
		Counts.SetNumZeroed(Capacity);
		int64 Draws = 0;
		for (int32 Round = 0; Round < 1500; ++Round)
		{
			if (!TestTrue(TEXT("Prioritized sampling works"), Store.SamplePrioritized(32, 1, 0.9f, Beta, Batch, Error)))
			{
				return false;
			}
			float MaxWeight = 0.0f;
			TArray<float> Expected;
			for (int32 Row = 0; Row < Batch.BatchSize; ++Row)
			{
				const int32 Slot = Batch.RowIds[Row];
				++Counts[Slot];
				++Draws;
				const double Probability = Naive.Leaf[Slot] / Total;
				const float Weight = FMath::Pow(static_cast<float>(Capacity) * static_cast<float>(Probability), -Beta);
				Expected.Add(Weight);
				MaxWeight = FMath::Max(MaxWeight, Weight);
			}
			for (int32 Row = 0; Row < Batch.BatchSize; ++Row)
			{
				if (!TestEqual(TEXT("Importance weights are normalized by the batch maximum"), Batch.Weights[Row], Expected[Row] / MaxWeight, 2.e-4f))
				{
					return false;
				}
				TestTrue(TEXT("Weights lie in (0, 1]"), Batch.Weights[Row] > 0.0f && Batch.Weights[Row] <= 1.0f + 1.e-6f);
			}
		}
		for (int32 Slot = 0; Slot < Capacity; ++Slot)
		{
			const double Probability = Naive.Leaf[Slot] / Total;
			const double Frequency = static_cast<double>(Counts[Slot]) / static_cast<double>(Draws);
			const double Tolerance = 5.0 * FMath::Sqrt(Probability * (1.0 - Probability) / static_cast<double>(Draws)) + 1.e-3;
			if (!TestTrue(*FString::Printf(TEXT("Slot %d is drawn in proportion to its priority (capacity %d)"), Slot, Capacity),
				FMath::Abs(Frequency - Probability) <= Tolerance))
			{
				return false;
			}
		}

		// Beta zero applies no correction; a changed alpha rebuilds uniform leaves.
		TestTrue(TEXT("Beta zero samples"), Store.SamplePrioritized(16, 1, 0.9f, 0.0f, Batch, Error));
		for (const float Weight : Batch.Weights)
		{
			TestEqual(TEXT("Unit weight"), Weight, 1.0f, 1.e-6f);
		}
		Store.SetPriorityAlpha(0.0f);
		Naive.SetAlpha(0.0f);
		for (int32 Slot = 0; Slot < Capacity; ++Slot)
		{
			TestEqual(TEXT("A changed alpha rebuilds the leaves"), Store.GetSlotPriority(Slot), Naive.Leaf[Slot]);
		}
		Store.SetPriorityAlpha(5.0f);
		TestEqual(TEXT("Alpha is clamped to one"), Store.GetPriorityAlpha(), 1.0f);

		// Clear empties the tree but keeps it allocated.
		Store.Clear();
		TestEqual(TEXT("Clear drops every step"), Store.GetCount(), 0);
		TestEqual(TEXT("Clear zeroes the total priority"), Store.GetTotalPriority(), 0.0f);
		TestTrue(TEXT("The tree stays allocated"), Store.IsPriorityTreeAllocated());
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLExpPrioritizedTail, "DeepRL.Experience.PrioritizedExcludesUnreadySteps",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLExpPrioritizedTail::RunTest(const FString& Parameters)
{
	using namespace DeepRLExperienceTestHelpers;
	FString Error;
	FRLExperienceStore Store;
	Store.Initialize(MakeLayout(16, 2), Error);
	Store.SetSeed(8);
	FRandomStream Random(71);
	TArray<FExpRefStep> Reference;
	int64 Episodes = 0;
	AppendEpisode(Store, Reference, Random, 6, EEndKind::Terminal, 2, 4, Episodes);
	AppendEpisode(Store, Reference, Random, 5, EEndKind::Open, 2, 4, Episodes);
	FRLExperienceBatch Batch;
	TestTrue(TEXT("Sampling works"), Store.SamplePrioritized(8, 2, 0.9f, 0.4f, Batch, Error));
	TArray<float> LeavesBefore;
	for (int32 Slot = 0; Slot < 11; ++Slot)
	{
		LeavesBefore.Add(Store.GetSlotPriority(Slot));
	}
	float TotalBefore = Store.GetTotalPriority();
	TestEqual(TEXT("Two steps of the running episode wait for n = 2"), Store.CountSampleableSteps(2), 9);
	// Distinct priorities on the ready steps: the unready steps must carry no probability mass at all.
	{
		TArray<int32> Ids;
		TArray<float> Errors;
		for (int32 Slot = 0; Slot < 9; ++Slot)
		{
			Ids.Add(Slot);
			Errors.Add(static_cast<float>(Slot));
		}
		Store.UpdatePriorities(Ids, Errors);
		for (int32 Slot = 0; Slot < 11; ++Slot)
		{
			LeavesBefore[Slot] = Store.GetSlotPriority(Slot);
		}
		TotalBefore = Store.GetTotalPriority();
	}
	double ReadyTotal = 0.0;
	for (int32 Slot = 0; Slot < 9; ++Slot)
	{
		ReadyTotal += LeavesBefore[Slot];
	}
	TArray<int32> Frequencies;
	Frequencies.SetNumZeroed(11);
	int64 TotalDraws = 0;
	TSet<int32> Seen;
	for (int32 Round = 0; Round < 800; ++Round)
	{
		if (!TestTrue(TEXT("Sampling works"), Store.SamplePrioritized(16, 2, 0.9f, 0.4f, Batch, Error)))
		{
			return false;
		}
		for (const int32 Slot : Batch.RowIds)
		{
			Seen.Add(Slot);
			++Frequencies[Slot];
			++TotalDraws;
		}
	}
	for (int32 Slot = 0; Slot < 9; ++Slot)
	{
		const double Probability = LeavesBefore[Slot] / ReadyTotal;
		const double Frequency = static_cast<double>(Frequencies[Slot]) / static_cast<double>(TotalDraws);
		TestTrue(*FString::Printf(TEXT("Ready slot %d is drawn in proportion to its priority among the ready steps"), Slot),
			FMath::Abs(Frequency - Probability) <= 5.0 * FMath::Sqrt(Probability * (1.0 - Probability) / static_cast<double>(TotalDraws)) + 1.e-3);
	}
	for (int32 Slot = 9; Slot < 11; ++Slot)
	{
		TestFalse(TEXT("A step whose window is not known is never drawn"), Seen.Contains(Slot));
	}
	TestEqual(TEXT("Every ready step is drawn"), Seen.Num(), 9);
	for (int32 Slot = 0; Slot < 11; ++Slot)
	{
		TestEqual(TEXT("Sampling leaves every priority as it was"), Store.GetSlotPriority(Slot), LeavesBefore[Slot]);
	}
	TestEqual(TEXT("And the total"), Store.GetTotalPriority(), TotalBefore, 1.e-4f);
	return true;
}

// --- Sequences --------------------------------------------------------------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLExpSequenceSampling, "DeepRL.Experience.SequenceSampling",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLExpSequenceSampling::RunTest(const FString& Parameters)
{
	using namespace DeepRLExperienceTestHelpers;
	FString Error;
	FRandomStream Random(81);
	FRLExperienceStore Store;
	Store.Initialize(MakeLayout(64, 2), Error);
	Store.SetSeed(2);
	TArray<FExpRefStep> Reference;
	int64 Episodes = 0;
	AppendEpisode(Store, Reference, Random, 7, EEndKind::Terminal, 2, 4, Episodes);
	AppendEpisode(Store, Reference, Random, 2, EEndKind::Truncated, 2, 4, Episodes);   // shorter than burn-in + 1
	AppendEpisode(Store, Reference, Random, 12, EEndKind::ExplicitBoundary, 2, 4, Episodes);
	AppendEpisode(Store, Reference, Random, 5, EEndKind::Terminal, 2, 4, Episodes);
	AppendEpisode(Store, Reference, Random, 4, EEndKind::Open, 2, 4, Episodes);

	const int32 Length = 4;
	const int32 BurnIn = 2;
	const int32 Total = Length + BurnIn;
	FRLExperienceSequenceBatch Batch;
	if (!TestTrue(TEXT("Sequence sampling works"), Store.SampleSequences(400, Length, BurnIn, 1, Batch, Error)))
	{
		return false;
	}
	TestEqual(TEXT("The batch reports its shape"), Batch.SequenceSteps, Total);
	const int32 ObsSize = 2;
	const int32 NewestGlobal = Reference.Num() - 1;
	TSet<int64> EpisodesUsed;
	int32 PaddedSequences = 0;
	for (int32 Sequence = 0; Sequence < Batch.NumSequences; ++Sequence)
	{
		int32 Real = 0;
		int64 EpisodeId = INDEX_NONE;
		int32 PreviousIndex = INDEX_NONE;
		bool bPadding = false;
		for (int32 Offset = 0; Offset < Total; ++Offset)
		{
			const int32 Cell = Sequence * Total + Offset;
			if (Batch.Mask[Cell] != 0)
			{
				if (!TestFalse(TEXT("A real step never follows a padded one"), bPadding))
				{
					return false;
				}
				++Real;
				if (EpisodeId == INDEX_NONE)
				{
					EpisodeId = Batch.EpisodeIds[Cell];
					EpisodesUsed.Add(EpisodeId);
				}
				if (!TestEqual(TEXT("A sequence never crosses an episode"), Batch.EpisodeIds[Cell], EpisodeId)
					|| !TestTrue(TEXT("Step indices are consecutive"), PreviousIndex == INDEX_NONE || Batch.StepIndices[Cell] == PreviousIndex + 1))
				{
					return false;
				}
				PreviousIndex = Batch.StepIndices[Cell];
				// Match the reference step: the global index follows from the episode and step index.
				int32 Global = INDEX_NONE;
				for (int32 G = 0; G < Reference.Num(); ++G)
				{
					if (Reference[G].Episode == EpisodeId && Reference[G].Index == PreviousIndex)
					{
						Global = G;
					}
				}
				if (!TestTrue(TEXT("The step exists in the reference"), Global != INDEX_NONE)
					|| !TestTrue(TEXT("The newest step of a running episode is never real"), Global != NewestGlobal)
					|| !TestEqual(TEXT("Reward matches"), Batch.Rewards[Cell], Reference[Global].Reward))
				{
					return false;
				}
				bool bSame = true;
				for (int32 I = 0; I < ObsSize; ++I)
				{
					bSame &= Batch.Observations[Cell * ObsSize + I] == Reference[Global].Obs[I];
					bSame &= Batch.NextObservations[Cell * ObsSize + I] == Reference[Global].Next[I];
				}
				if (!TestTrue(TEXT("Observation and successor match"), bSame))
				{
					return false;
				}
			}
			else
			{
				bPadding = true;
				bool bZero = Batch.Flags[Cell] == 0 && Batch.Rewards[Cell] == 0.0f && Batch.EpisodeIds[Cell] == 0 && Batch.StepIndices[Cell] == 0;
				for (int32 I = 0; I < ObsSize; ++I)
				{
					bZero &= Batch.Observations[Cell * ObsSize + I] == 0.0f && Batch.NextObservations[Cell * ObsSize + I] == 0.0f;
				}
				if (!TestTrue(TEXT("Padded steps are zero-filled"), bZero))
				{
					return false;
				}
			}
		}
		if (bPadding)
		{
			++PaddedSequences;
		}
		if (!TestTrue(TEXT("A sequence has at least burn-in + 1 real steps"), Real >= BurnIn + 1))
		{
			return false;
		}
	}
	TestFalse(TEXT("The episode shorter than burn-in + 1 is never chosen"), EpisodesUsed.Contains(1));
	TestTrue(TEXT("Longer episodes are used"), EpisodesUsed.Contains(0) && EpisodesUsed.Contains(2) && EpisodesUsed.Contains(3));
	TestTrue(TEXT("Some sequences are padded where an episode ends early"), PaddedSequences > 0);

	// Stride: starts sit on multiples of the stride.
	TestTrue(TEXT("Strided sampling works"), Store.SampleSequences(300, Length, 0, 3, Batch, Error));
	for (int32 Sequence = 0; Sequence < Batch.NumSequences; ++Sequence)
	{
		TestEqual(TEXT("A strided start has a step index that is a multiple of the stride"),
			Batch.StepIndices[Sequence * Batch.SequenceSteps] % 3, 0);
	}

	// Invalid requests.
	TestFalse(TEXT("A zero length is refused"), Store.SampleSequences(4, 0, 0, 1, Batch, Error));
	TestFalse(TEXT("A negative burn-in is refused"), Store.SampleSequences(4, 4, -1, 1, Batch, Error));
	TestFalse(TEXT("A zero stride is refused"), Store.SampleSequences(4, 4, 0, 0, Batch, Error));
	TestFalse(TEXT("A burn-in no episode can satisfy is refused"), Store.SampleSequences(4, 4, 30, 1, Batch, Error));
	TestEqual(TEXT("A refused call returns an empty batch"), Batch.NumSequences, 0);
	return true;
}

// --- Ordered ---------------------------------------------------------------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLExpOrderedAndClear, "DeepRL.Experience.OrderedAndClear",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLExpOrderedAndClear::RunTest(const FString& Parameters)
{
	using namespace DeepRLExperienceTestHelpers;
	FString Error;
	FRLExperienceLayout Layout;
	Layout.Capacity = 6;
	Layout.ObservationSize = 3;
	Layout.ActionSize = 2;
	Layout.bDiscreteAction = false;
	Layout.bTracksNextObservation = false;
	Layout.ExtraChannelSizes = { 2, 1, 1, 1, 1 }; // pre-tanh action, old log probability, old value, advantage, return
	FRLExperienceStore Store;
	if (!TestTrue(TEXT("An ordered store initializes"), Store.Initialize(Layout, Error)))
	{
		return false;
	}
	FRandomStream Random(91);
	TArray<TArray<float>> Observations;
	TArray<TArray<float>> ExtrasList;
	for (int32 Step = 0; Step < 10; ++Step)
	{
		const TArray<float> Obs = MakeObs(Random, 3);
		const TArray<float> Action = MakeObs(Random, 2);
		const TArray<float> Extras = MakeObs(Random, 6);
		FRLExperienceStepInput Input;
		Input.Observation = Obs;
		Input.Action = Action;
		Input.Reward = static_cast<float>(Step);
		Input.bTerminated = Step % 4 == 3;
		Input.Extras = Extras;
		if (!TestTrue(TEXT("A step is accepted"), Store.AppendStep(Input, Error)))
		{
			return false;
		}
		Observations.Add(Obs);
		ExtrasList.Add(Extras);
	}
	TestEqual(TEXT("The ring keeps the capacity"), Store.GetCount(), 6);

	FRLExperienceBatch Batch;
	if (!TestTrue(TEXT("Ordered read works"), Store.GetOrdered(Batch, Error)))
	{
		return false;
	}
	TestEqual(TEXT("Ordered read returns every stored step"), Batch.BatchSize, 6);
	for (int32 Row = 0; Row < 6; ++Row)
	{
		const int32 Global = 4 + Row; // the oldest retained step is the fifth appended
		TestEqual(TEXT("Rows are in write order"), Batch.Rewards[Row], static_cast<float>(Global));
		TestEqual(TEXT("Termination maps to the flag"), static_cast<int32>(Batch.Terminated[Row]), Global % 4 == 3 ? 1 : 0);
		bool bSame = true;
		for (int32 I = 0; I < 3; ++I)
		{
			bSame &= Batch.Observations[Row * 3 + I] == Observations[Global][I];
		}
		for (int32 I = 0; I < 6; ++I)
		{
			bSame &= Batch.Extras[Row * 6 + I] == ExtrasList[Global][I];
		}
		TestTrue(TEXT("Observations and extras match"), bSame);
	}

	// Extra channels are read and written by channel.
	TArray<float> Advantage;
	TestTrue(TEXT("A channel can be read"), Store.CopyExtraChannel(2, 3, Advantage) && Advantage.Num() == 1 && Advantage[0] == ExtrasList[6][4]);
	const float NewAdvantage = 0.75f;
	TestTrue(TEXT("A channel can be written"), Store.SetExtraChannel(2, 3, MakeArrayView(&NewAdvantage, 1)));
	TestTrue(TEXT("The write is visible"), Store.CopyExtraChannel(2, 3, Advantage) && Advantage[0] == 0.75f);
	TArray<float> Other;
	TestTrue(TEXT("Other channels are untouched"), Store.CopyExtraChannel(2, 4, Other) && Other[0] == ExtrasList[6][5]);
	TestFalse(TEXT("A wrong channel size is refused"), Store.SetExtraChannel(2, 0, MakeArrayView(&NewAdvantage, 1)));
	const float NanValue = std::numeric_limits<float>::quiet_NaN();
	TestFalse(TEXT("A non-finite value is refused"), Store.SetExtraChannel(2, 3, MakeArrayView(&NanValue, 1)));
	TestFalse(TEXT("A bad channel is refused"), Store.SetExtraChannel(2, 9, MakeArrayView(&NewAdvantage, 1)));
	TestFalse(TEXT("A bad index is refused"), Store.SetExtraChannel(17, 3, MakeArrayView(&NewAdvantage, 1)));

	// Clear keeps layout, seed and pages, drops the steps, and restarts episode numbering.
	Store.SetSeed(12);
	const int64 BytesFull = Store.GetAllocatedBytes();
	Store.Clear();
	TestEqual(TEXT("Clear drops every step"), Store.GetCount(), 0);
	TestEqual(TEXT("Clear keeps the allocated pages for the next rollout"), Store.GetAllocatedBytes(), BytesFull);
	TestTrue(TEXT("Clear keeps the layout and the seed"), Store.IsInitialized() && Store.GetCapacity() == 6 && Store.IsSeeded() && Store.GetSeed() == 12);
	TestTrue(TEXT("An empty store reads as an empty batch"), Store.GetOrdered(Batch, Error) && Batch.BatchSize == 0);
	FRLExperienceStepInput Input;
	const TArray<float> Obs = { 1.f, 2.f, 3.f };
	const TArray<float> Action = { 0.f, 0.f };
	const TArray<float> Extras = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
	Input.Observation = Obs;
	Input.Action = Action;
	Input.Extras = Extras;
	TestTrue(TEXT("A step is accepted after Clear"), Store.AppendStep(Input, Error));
	FRLExperienceStepInfo Info;
	Store.GetStepInfo(0, Info);
	TestTrue(TEXT("Numbering restarts after Clear"), Info.EpisodeId == 0 && Info.StepIndex == 0);
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
