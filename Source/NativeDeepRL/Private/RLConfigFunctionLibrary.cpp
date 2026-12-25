// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "RLConfigFunctionLibrary.h"

#include "Misc/DateTime.h"
#include "Misc/Paths.h"

namespace
{
	/** Reduces a label to lowercase alphanumeric characters: "Leaky ReLU" -> "leakyrelu". */
	FString NormalizeToken(const FString& In)
	{
		FString Out;
		Out.Reserve(In.Len());
		for (const TCHAR C : In)
		{
			if (FChar::IsAlnum(C))
			{
				Out.AppendChar(FChar::ToLower(C));
			}
		}
		return Out;
	}

	/** Matches an enum value by its normalized C++ name or display name. */
	bool ParseEnumValueFromUEnum(const UEnum* EnumPtr, const FString& OptionText, int64& OutValue)
	{
		if (EnumPtr == nullptr)
		{
			return false;
		}

		const FString Wanted = NormalizeToken(OptionText);
		if (Wanted.IsEmpty())
		{
			return false;
		}

		// NumEnums() includes the automatically generated _MAX entry.
		const int32 NumValues = EnumPtr->NumEnums() - 1;

		for (int32 Index = 0; Index < NumValues; ++Index)
		{
			const FString EnumName = NormalizeToken(EnumPtr->GetNameStringByIndex(Index));
			const FString DisplayName = NormalizeToken(EnumPtr->GetDisplayNameTextByIndex(Index).ToString());

			if (Wanted == EnumName || Wanted == DisplayName)
			{
				OutValue = EnumPtr->GetValueByIndex(Index);
				return true;
			}
		}

		static const TMap<FString, FString> ExplicitAliases = {
			{ TEXT("xavierglorot"), TEXT("xavier") },
			{ TEXT("uniform11"), TEXT("uniform") }
		};
		const FString* AliasedEnumName = ExplicitAliases.Find(Wanted);
		if (AliasedEnumName == nullptr)
		{
			return false;
		}

		for (int32 Index = 0; Index < NumValues; ++Index)
		{
			const FString EnumName = NormalizeToken(EnumPtr->GetNameStringByIndex(Index));
			if (EnumName == *AliasedEnumName)
			{
				OutValue = EnumPtr->GetValueByIndex(Index);
				return true;
			}
		}

		return false;
	}

	/** Typed wrapper that parses a compile-time C++ enum. */
	template <typename TEnum>
	bool ParseEnumByText(const FString& OptionText, TEnum& OutValue)
	{
		int64 RawValue = 0;
		if (!ParseEnumValueFromUEnum(StaticEnum<TEnum>(), OptionText, RawValue))
		{
			return false;
		}

		OutValue = static_cast<TEnum>(RawValue);
		return true;
	}

	/** Display labels in declaration order, excluding the _MAX entry. */
	TArray<FString> GetOptionNamesFromUEnum(const UEnum* EnumPtr)
	{
		TArray<FString> Options;

		if (EnumPtr == nullptr)
		{
			return Options;
		}

		const int32 NumValues = EnumPtr->NumEnums() - 1;
		Options.Reserve(NumValues);

		for (int32 Index = 0; Index < NumValues; ++Index)
		{
			FString Label = EnumPtr->GetDisplayNameTextByIndex(Index).ToString();
			if (Label.IsEmpty())
			{
				Label = EnumPtr->GetNameStringByIndex(Index);
			}
			Options.Add(Label);
		}

		return Options;
	}
	/** Typed wrapper that lists labels for a compile-time C++ enum. */
	template <typename TEnum>
	TArray<FString> GetEnumOptionNames()
	{
		return GetOptionNamesFromUEnum(StaticEnum<TEnum>());
	}
}

bool URLConfigFunctionLibrary::ParseActivationFunction(const FString& OptionText, ENNActivationFunction& OutValue)
{
	OutValue = ENNActivationFunction::Linear;
	return ParseEnumByText<ENNActivationFunction>(OptionText, OutValue);
}

bool URLConfigFunctionLibrary::ParseOptimizer(const FString& OptionText, ENNOptimizer& OutValue)
{
	OutValue = ENNOptimizer::Adam;
	return ParseEnumByText<ENNOptimizer>(OptionText, OutValue);
}

bool URLConfigFunctionLibrary::ParseWeightInit(const FString& OptionText, ENNWeightInit& OutValue)
{
	OutValue = ENNWeightInit::He;
	return ParseEnumByText<ENNWeightInit>(OptionText, OutValue);
}

bool URLConfigFunctionLibrary::ParseLossType(const FString& OptionText, ENNLossType& OutValue)
{
	OutValue = ENNLossType::Gradient_clipping;
	return ParseEnumByText<ENNLossType>(OptionText, OutValue);
}

TArray<FString> URLConfigFunctionLibrary::GetActivationOptionNames()
{
	return GetEnumOptionNames<ENNActivationFunction>();
}

TArray<FString> URLConfigFunctionLibrary::GetOptimizerOptionNames()
{
	return GetEnumOptionNames<ENNOptimizer>();
}

TArray<FString> URLConfigFunctionLibrary::GetWeightInitOptionNames()
{
	return GetEnumOptionNames<ENNWeightInit>();
}

TArray<FString> URLConfigFunctionLibrary::GetLossTypeOptionNames()
{
	return GetEnumOptionNames<ENNLossType>();
}

FString URLConfigFunctionLibrary::MakeSafeRunName(const FString& ExperimentName, int32 Seed, bool bAppendSeed, bool bAppendTimestamp)
{
	// Use the same normalization as UDeepQLearningAgent::SetExperimentName so the CSV, model,
	// and replay sidecar share exactly the same identifier.
	FString BaseName = ExperimentName.TrimStartAndEnd();
	BaseName.ReplaceInline(TEXT(" "), TEXT("_"));
	BaseName = FPaths::MakeValidFileName(BaseName, TEXT('_'));
	if (BaseName.IsEmpty())
	{
		BaseName = TEXT("DQL_Experiment");
	}

	const FString SeedSuffix = bAppendSeed ? FString::Printf(TEXT("_seed%d"), Seed) : FString();
	const FString TimestampSuffix = bAppendTimestamp
		? TEXT("_") + FDateTime::Now().ToString(TEXT("%Y.%m.%d-%H.%M.%S"))
		: FString();
	const int32 MaxRootLength = FMath::Max(1, 80 - SeedSuffix.Len() - TimestampSuffix.Len());
	BaseName = BaseName.Left(MaxRootLength);
	return BaseName + SeedSuffix + TimestampSuffix;
}
