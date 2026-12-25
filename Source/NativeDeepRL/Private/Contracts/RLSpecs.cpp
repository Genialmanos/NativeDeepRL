// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Contracts/RLSpecs.h"

namespace RLSpecsPrivate
{
	int32 RLSpecsExpectedRank(ERLTensorLayout Layout)
	{
		switch (Layout)
		{
		case ERLTensorLayout::Vector: return 1;
		case ERLTensorLayout::ChannelsHeightWidth: return 3;
		case ERLTensorLayout::TimeFeatures: return 2;
		default: return INDEX_NONE;
		}
	}
}

int64 FRLTensorSpec::NumElements() const
{
	if (Shape.IsEmpty())
	{
		return INDEX_NONE;
	}
	int64 Product = 1;
	for (const int32 Dimension : Shape)
	{
		if (Dimension <= 0 || Product > MAX_int64 / static_cast<int64>(Dimension))
		{
			return INDEX_NONE;
		}
		Product *= static_cast<int64>(Dimension);
	}
	return Product;
}

bool FRLTensorSpec::Validate(FString& OutError) const
{
	const FString Label = Name.IsNone() ? FString(TEXT("unnamed segment")) : Name.ToString();
	if (Shape.IsEmpty())
	{
		OutError = FString::Printf(TEXT("%s: shape is empty"), *Label);
		return false;
	}
	for (const int32 Dimension : Shape)
	{
		if (Dimension <= 0)
		{
			OutError = FString::Printf(TEXT("%s: dimension %d is not positive"), *Label, Dimension);
			return false;
		}
	}
	const int32 ExpectedRank = RLSpecsPrivate::RLSpecsExpectedRank(Layout);
	if (ExpectedRank == INDEX_NONE || Shape.Num() != ExpectedRank)
	{
		OutError = FString::Printf(TEXT("%s: layout expects %d dimensions, shape has %d"), *Label, ExpectedRank, Shape.Num());
		return false;
	}
	if (DType != ERLDType::Float32 && DType != ERLDType::Int32)
	{
		OutError = FString::Printf(TEXT("%s: element type is reserved"), *Label);
		return false;
	}
	const int64 Count = NumElements();
	if (Count == INDEX_NONE || Count > RLSpecs::MaxElements)
	{
		OutError = FString::Printf(TEXT("%s: element count overflows the %lld limit"), *Label, RLSpecs::MaxElements);
		return false;
	}
	return true;
}

int64 FRLObservationSpec::TotalElements() const
{
	if (Segments.IsEmpty())
	{
		return INDEX_NONE;
	}
	int64 Total = 0;
	for (const FRLTensorSpec& Segment : Segments)
	{
		const int64 Count = Segment.NumElements();
		if (Count == INDEX_NONE || Count > RLSpecs::MaxElements - Total)
		{
			return INDEX_NONE;
		}
		Total += Count;
	}
	return Total;
}

bool FRLObservationSpec::Validate(FString& OutError) const
{
	if (Segments.IsEmpty())
	{
		OutError = TEXT("observation spec has no segment");
		return false;
	}
	TSet<FName> Names;
	for (const FRLTensorSpec& Segment : Segments)
	{
		if (!Segment.Validate(OutError))
		{
			return false;
		}
		if (!Segment.Name.IsNone())
		{
			bool bAlreadyPresent = false;
			Names.Add(Segment.Name, &bAlreadyPresent);
			if (bAlreadyPresent)
			{
				OutError = FString::Printf(TEXT("segment name %s is used twice"), *Segment.Name.ToString());
				return false;
			}
		}
	}
	if (TotalElements() == INDEX_NONE)
	{
		OutError = FString::Printf(TEXT("total element count overflows the %lld limit"), RLSpecs::MaxElements);
		return false;
	}
	return true;
}

FRLObservationSpec FRLObservationSpec::MakeVector(int32 NumFeatures, FName Name)
{
	FRLObservationSpec Spec;
	FRLTensorSpec& Segment = Spec.Segments.AddDefaulted_GetRef();
	Segment.Name = Name;
	Segment.Shape = { NumFeatures };
	Segment.DType = ERLDType::Float32;
	Segment.Layout = ERLTensorLayout::Vector;
	return Spec;
}

int32 FRLActionSpec::GetActionDimension() const
{
	return Kind == ERLActionKind::ContinuousBox ? Low.Num() : 1;
}

bool FRLActionSpec::Validate(FString& OutError) const
{
	switch (Kind)
	{
	case ERLActionKind::Discrete:
	case ERLActionKind::ChoiceSet:
		if (NumActions <= 0)
		{
			OutError = FString::Printf(TEXT("action count %d is not positive"), NumActions);
			return false;
		}
		if (!Low.IsEmpty() || !High.IsEmpty())
		{
			OutError = TEXT("bounds are only meaningful for a continuous box");
			return false;
		}
		return true;
	case ERLActionKind::ContinuousBox:
		if (NumActions != 0)
		{
			OutError = TEXT("a continuous box takes its dimension from its bounds; NumActions must be 0");
			return false;
		}
		if (Low.IsEmpty() || Low.Num() != High.Num())
		{
			OutError = FString::Printf(TEXT("bounds must be nonempty and of equal length (%d low, %d high)"), Low.Num(), High.Num());
			return false;
		}
		for (int32 Index = 0; Index < Low.Num(); ++Index)
		{
			if (!FMath::IsFinite(Low[Index]) || !FMath::IsFinite(High[Index]) || !(Low[Index] < High[Index]))
			{
				OutError = FString::Printf(TEXT("bound %d must be finite with Low < High"), Index);
				return false;
			}
		}
		return true;
	default:
		OutError = TEXT("unknown action kind");
		return false;
	}
}

FRLActionSpec FRLActionSpec::MakeDiscrete(int32 InNumActions)
{
	FRLActionSpec Spec;
	Spec.Kind = ERLActionKind::Discrete;
	Spec.NumActions = InNumActions;
	return Spec;
}

FRLActionSpec FRLActionSpec::MakeContinuousBox(const TArray<float>& InLow, const TArray<float>& InHigh)
{
	FRLActionSpec Spec;
	Spec.Kind = ERLActionKind::ContinuousBox;
	Spec.Low = InLow;
	Spec.High = InHigh;
	return Spec;
}
