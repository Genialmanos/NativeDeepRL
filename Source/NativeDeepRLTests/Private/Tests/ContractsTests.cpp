// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

// Tests of the observation and action specs (extension contract 1).

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "Contracts/RLSpecs.h"

#include <limits>

namespace RLContractsTestHelpers
{
	FRLTensorSpec MakeSegment(const TArray<int32>& Shape, ERLTensorLayout Layout, FName Name = NAME_None,
		ERLDType DType = ERLDType::Float32)
	{
		FRLTensorSpec Segment;
		Segment.Name = Name;
		Segment.Shape = Shape;
		Segment.Layout = Layout;
		Segment.DType = DType;
		return Segment;
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLTensorSpecTest,
	"DeepRL.Contracts.Specs.TensorSpecCountsAndValidates",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLTensorSpecTest::RunTest(const FString& Parameters)
{
	using namespace RLContractsTestHelpers;
	FString Error;

	const FRLTensorSpec Vector = MakeSegment({ 7 }, ERLTensorLayout::Vector);
	TestEqual(TEXT("A vector counts its features"), Vector.NumElements(), static_cast<int64>(7));
	TestTrue(TEXT("A vector is valid"), Vector.Validate(Error));

	const FRLTensorSpec Image = MakeSegment({ 4, 5, 5 }, ERLTensorLayout::ChannelsHeightWidth);
	TestEqual(TEXT("An image counts C*H*W"), Image.NumElements(), static_cast<int64>(100));
	TestTrue(TEXT("An image is valid"), Image.Validate(Error));

	const FRLTensorSpec Sequence = MakeSegment({ 3, 4 }, ERLTensorLayout::TimeFeatures, NAME_None, ERLDType::Int32);
	TestEqual(TEXT("A sequence counts T*F"), Sequence.NumElements(), static_cast<int64>(12));
	TestTrue(TEXT("An Int32 sequence is valid"), Sequence.Validate(Error));

	TestEqual(TEXT("An empty shape has no count"), MakeSegment({}, ERLTensorLayout::Vector).NumElements(), static_cast<int64>(INDEX_NONE));
	TestFalse(TEXT("An empty shape is invalid"), MakeSegment({}, ERLTensorLayout::Vector).Validate(Error));
	TestEqual(TEXT("A zero dimension has no count"), MakeSegment({ 4, 0, 5 }, ERLTensorLayout::ChannelsHeightWidth).NumElements(), static_cast<int64>(INDEX_NONE));
	TestFalse(TEXT("A zero dimension is invalid"), MakeSegment({ 4, 0, 5 }, ERLTensorLayout::ChannelsHeightWidth).Validate(Error));
	TestFalse(TEXT("A negative dimension is invalid"), MakeSegment({ -3 }, ERLTensorLayout::Vector).Validate(Error));
	TestFalse(TEXT("A rank that disagrees with the layout is invalid"), MakeSegment({ 4, 5 }, ERLTensorLayout::ChannelsHeightWidth).Validate(Error));
	TestFalse(TEXT("A vector with two dimensions is invalid"), MakeSegment({ 4, 5 }, ERLTensorLayout::Vector).Validate(Error));
	TestFalse(TEXT("The reserved UInt8 element type is refused"),
		MakeSegment({ 7 }, ERLTensorLayout::Vector, NAME_None, ERLDType::UInt8).Validate(Error));

	// 2^31 - 1 cubed overflows int64; the count must report it instead of wrapping.
	const FRLTensorSpec Huge = MakeSegment({ MAX_int32, MAX_int32, MAX_int32 }, ERLTensorLayout::ChannelsHeightWidth);
	TestEqual(TEXT("An int64 overflow has no count"), Huge.NumElements(), static_cast<int64>(INDEX_NONE));
	TestFalse(TEXT("An int64 overflow is invalid"), Huge.Validate(Error));

	// The count fits int64 but not a runtime TArray<float>.
	const FRLTensorSpec TooLarge = MakeSegment({ 65536, 65536 }, ERLTensorLayout::TimeFeatures);
	TestEqual(TEXT("A large count is computed exactly"), TooLarge.NumElements(), static_cast<int64>(65536) * 65536);
	TestFalse(TEXT("A count above the int32 bound is invalid"), TooLarge.Validate(Error));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLObservationSpecTest,
	"DeepRL.Contracts.Specs.ObservationSegmentsConcatenate",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLObservationSpecTest::RunTest(const FString& Parameters)
{
	using namespace RLContractsTestHelpers;
	FString Error;

	// An image block followed by a small vector, as a radius-2 grid view plus two scalars would be.
	FRLObservationSpec Spec;
	Spec.Segments = {
		MakeSegment({ 4, 5, 5 }, ERLTensorLayout::ChannelsHeightWidth, TEXT("View")),
		MakeSegment({ 2 }, ERLTensorLayout::Vector, TEXT("Extra")),
	};
	TestEqual(TEXT("Segments concatenate"), Spec.TotalElements(), static_cast<int64>(102));
	TestTrue(TEXT("The concatenated spec is valid"), Spec.Validate(Error));

	const FRLObservationSpec Vector = FRLObservationSpec::MakeVector(364);
	TestEqual(TEXT("MakeVector builds one segment"), Vector.Segments.Num(), 1);
	TestEqual(TEXT("MakeVector counts its features"), Vector.TotalElements(), static_cast<int64>(364));
	TestTrue(TEXT("MakeVector is valid"), Vector.Validate(Error));

	const FRLObservationSpec Empty;
	TestEqual(TEXT("An empty spec has no count"), Empty.TotalElements(), static_cast<int64>(INDEX_NONE));
	TestFalse(TEXT("An empty spec is invalid"), Empty.Validate(Error));

	FRLObservationSpec Duplicate = Spec;
	Duplicate.Segments[1].Name = TEXT("View");
	TestFalse(TEXT("Duplicate segment names are invalid"), Duplicate.Validate(Error));

	FRLObservationSpec Unnamed;
	Unnamed.Segments = { MakeSegment({ 3 }, ERLTensorLayout::Vector), MakeSegment({ 3 }, ERLTensorLayout::Vector) };
	TestTrue(TEXT("Several unnamed segments are allowed"), Unnamed.Validate(Error));

	FRLObservationSpec WithInvalidSegment = Spec;
	WithInvalidSegment.Segments.Add(MakeSegment({ 0 }, ERLTensorLayout::Vector));
	TestEqual(TEXT("An invalid segment voids the total"), WithInvalidSegment.TotalElements(), static_cast<int64>(INDEX_NONE));
	TestFalse(TEXT("An invalid segment voids the spec"), WithInvalidSegment.Validate(Error));

	// Each segment fits the bound alone; their sum does not.
	FRLObservationSpec Overflowing;
	Overflowing.Segments = {
		MakeSegment({ MAX_int32 }, ERLTensorLayout::Vector),
		MakeSegment({ 1 }, ERLTensorLayout::Vector),
	};
	TestTrue(TEXT("The first segment alone is valid"), Overflowing.Segments[0].Validate(Error));
	TestEqual(TEXT("A sum above the bound has no total"), Overflowing.TotalElements(), static_cast<int64>(INDEX_NONE));
	TestFalse(TEXT("A sum above the bound is invalid"), Overflowing.Validate(Error));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLActionSpecTest,
	"DeepRL.Contracts.Specs.ActionSpecValidates",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLActionSpecTest::RunTest(const FString& Parameters)
{
	FString Error;
	const float NaN = std::numeric_limits<float>::quiet_NaN();
	const float Infinity = std::numeric_limits<float>::infinity();

	TestTrue(TEXT("A discrete spec is valid"), FRLActionSpec::MakeDiscrete(5).Validate(Error));
	TestEqual(TEXT("A discrete action carries one value"), FRLActionSpec::MakeDiscrete(5).GetActionDimension(), 1);
	TestFalse(TEXT("Zero discrete actions are invalid"), FRLActionSpec::MakeDiscrete(0).Validate(Error));
	FRLActionSpec DiscreteWithBounds = FRLActionSpec::MakeDiscrete(3);
	DiscreteWithBounds.Low = { 0.0f };
	DiscreteWithBounds.High = { 1.0f };
	TestFalse(TEXT("Bounds on a discrete spec are invalid"), DiscreteWithBounds.Validate(Error));

	FRLActionSpec Choices;
	Choices.Kind = ERLActionKind::ChoiceSet;
	Choices.NumActions = 8;
	TestTrue(TEXT("A choice set with an upper bound is valid"), Choices.Validate(Error));
	Choices.NumActions = -1;
	TestFalse(TEXT("A negative choice bound is invalid"), Choices.Validate(Error));

	const FRLActionSpec Box = FRLActionSpec::MakeContinuousBox({ -1.0f, 0.0f }, { 1.0f, 2.0f });
	TestTrue(TEXT("A continuous box is valid"), Box.Validate(Error));
	TestEqual(TEXT("A box action carries one value per dimension"), Box.GetActionDimension(), 2);
	TestFalse(TEXT("Mismatched bound lengths are invalid"), FRLActionSpec::MakeContinuousBox({ -1.0f }, { 1.0f, 2.0f }).Validate(Error));
	TestFalse(TEXT("Empty bounds are invalid"), FRLActionSpec::MakeContinuousBox({}, {}).Validate(Error));
	TestFalse(TEXT("Equal bounds are invalid"), FRLActionSpec::MakeContinuousBox({ 1.0f }, { 1.0f }).Validate(Error));
	TestFalse(TEXT("Inverted bounds are invalid"), FRLActionSpec::MakeContinuousBox({ 2.0f }, { 1.0f }).Validate(Error));
	TestFalse(TEXT("A NaN bound is invalid"), FRLActionSpec::MakeContinuousBox({ NaN }, { 1.0f }).Validate(Error));
	TestFalse(TEXT("An infinite bound is invalid"), FRLActionSpec::MakeContinuousBox({ -1.0f }, { Infinity }).Validate(Error));
	FRLActionSpec BoxWithCount = Box;
	BoxWithCount.NumActions = 2;
	TestFalse(TEXT("A box with an action count is invalid"), BoxWithCount.Validate(Error));
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
