// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "IO/RLPathPolicy.h"

#include "Misc/Paths.h"

// Unity builds merge anonymous namespaces across translation units, so file-local helpers live in
// a uniquely named namespace with a prefix.
namespace RLPathPolicyPrivate
{
	const TCHAR* const RLPathPolicyReservedNames[] = {
		TEXT("CON"), TEXT("PRN"), TEXT("AUX"), TEXT("NUL"), TEXT("CONIN$"), TEXT("CONOUT$"),
		TEXT("COM0"), TEXT("COM1"), TEXT("COM2"), TEXT("COM3"), TEXT("COM4"),
		TEXT("COM5"), TEXT("COM6"), TEXT("COM7"), TEXT("COM8"), TEXT("COM9"),
		TEXT("LPT0"), TEXT("LPT1"), TEXT("LPT2"), TEXT("LPT3"), TEXT("LPT4"),
		TEXT("LPT5"), TEXT("LPT6"), TEXT("LPT7"), TEXT("LPT8"), TEXT("LPT9"),
	};

	/** Windows maps "CON", "con.txt" and "CON .bin" to the same device. */
	bool RLPathPolicyIsReservedDeviceName(const FString& Segment)
	{
		FString Base = Segment;
		int32 DotIndex = INDEX_NONE;
		if (Base.FindChar(TEXT('.'), DotIndex))
		{
			Base.LeftInline(DotIndex);
		}
		Base.TrimEndInline();
		for (const TCHAR* Reserved : RLPathPolicyReservedNames)
		{
			if (Base.Equals(Reserved, ESearchCase::IgnoreCase))
			{
				return true;
			}
		}
		return false;
	}

	/** Splits a '/'-separated path and drops empty segments. */
	void RLPathPolicySplitSegments(const FString& Path, TArray<FString>& OutSegments)
	{
		OutSegments.Reset();
		Path.ParseIntoArray(OutSegments, TEXT("/"), /*InCullEmpty*/ true);
	}

	bool RLPathPolicyHasParentSegment(const TArray<FString>& Segments)
	{
		for (const FString& Segment : Segments)
		{
			if (Segment == TEXT(".."))
			{
				return true;
			}
		}
		return false;
	}

	/**
	 * Applies every rule and returns the kept segments ("." removed). The caller resolves them.
	 */
	bool RLPathPolicyValidate(const FString& Relative, TArray<FString>& OutSegments, FString& OutError)
	{
		OutSegments.Reset();
		if (Relative.IsEmpty())
		{
			OutError = TEXT("path is empty");
			return false;
		}

		const FString Normalized = Relative.Replace(TEXT("\\"), TEXT("/"));
		if (Normalized.StartsWith(TEXT("/")))
		{
			// Covers POSIX roots, Windows rooted paths and UNC paths ("\\server\share").
			OutError = TEXT("absolute, rooted or UNC path");
			return false;
		}
		if (Normalized.Len() >= 2 && FChar::IsAlpha(Normalized[0]) && Normalized[1] == TEXT(':'))
		{
			OutError = TEXT("drive letter");
			return false;
		}
		int32 ColonIndex = INDEX_NONE;
		if (Normalized.FindChar(TEXT(':'), ColonIndex))
		{
			OutError = TEXT("embedded ':'");
			return false;
		}
		if (!FPaths::IsRelative(Normalized))
		{
			OutError = TEXT("absolute path");
			return false;
		}

		TArray<FString> Segments;
		RLPathPolicySplitSegments(Normalized, Segments);
		for (const FString& Segment : Segments)
		{
			if (Segment == TEXT(".."))
			{
				OutError = TEXT("parent directory segment '..'");
				return false;
			}
			if (Segment == TEXT("."))
			{
				continue;
			}
			if (Segment.EndsWith(TEXT(".")) || Segment.EndsWith(TEXT(" ")))
			{
				OutError = FString::Printf(TEXT("segment '%s' ends with a dot or a space"), *Segment);
				return false;
			}
			if (RLPathPolicyIsReservedDeviceName(Segment))
			{
				OutError = FString::Printf(TEXT("reserved device name '%s'"), *Segment);
				return false;
			}
			OutSegments.Add(Segment);
		}
		if (OutSegments.IsEmpty())
		{
			OutError = TEXT("path names no file or directory");
			return false;
		}
		// An empty run or file name turns "Models/" + ".bin" into a nameless file that every
		// later save with an empty name silently overwrites.
		if (OutSegments.Last().StartsWith(TEXT(".")))
		{
			OutError = FString::Printf(TEXT("file name '%s' has nothing before its extension"), *OutSegments.Last());
			return false;
		}
		return true;
	}
}

FString RLPathPolicy::GetRootDirectory(ERoot Root)
{
	FString Directory;
	switch (Root)
	{
	case ERoot::SavedModels:
		Directory = FPaths::ProjectSavedDir() / TEXT("Models/");
		break;
	case ERoot::Saved:
		Directory = FPaths::ProjectSavedDir();
		break;
	case ERoot::Project:
	default:
		Directory = FPaths::ProjectDir();
		break;
	}
	Directory = FPaths::ConvertRelativePathToFull(Directory);
	Directory.ReplaceInline(TEXT("\\"), TEXT("/"));
	if (!Directory.EndsWith(TEXT("/")))
	{
		Directory += TEXT("/");
	}
	return Directory;
}

bool RLPathPolicy::ValidateRelativePath(const FString& Relative, FString& OutError)
{
	TArray<FString> Segments;
	return RLPathPolicyPrivate::RLPathPolicyValidate(Relative, Segments, OutError);
}

bool RLPathPolicy::ResolveUnderRoot(ERoot Root, const FString& Relative, FString& OutAbsolute, FString& OutError)
{
	OutAbsolute.Reset();
	TArray<FString> Segments;
	if (!RLPathPolicyPrivate::RLPathPolicyValidate(Relative, Segments, OutError))
	{
		return false;
	}

	const FString RootDirectory = GetRootDirectory(Root);
	FString Absolute = RootDirectory + FString::Join(Segments, TEXT("/"));
	if (!FPaths::CollapseRelativeDirectories(Absolute))
	{
		OutError = TEXT("path cannot be collapsed");
		return false;
	}

	// Defense in depth: the collapsed result is checked again, segment by segment and by prefix.
	TArray<FString> CollapsedSegments;
	RLPathPolicyPrivate::RLPathPolicySplitSegments(Absolute, CollapsedSegments);
	if (RLPathPolicyPrivate::RLPathPolicyHasParentSegment(CollapsedSegments)
		|| !Absolute.StartsWith(RootDirectory, ESearchCase::CaseSensitive)
		|| Absolute.Len() <= RootDirectory.Len())
	{
		OutError = TEXT("resolved path leaves its root directory");
		return false;
	}

	OutAbsolute = MoveTemp(Absolute);
	return true;
}

bool RLPathPolicy::ResolvePrefixedFile(ERoot Root, const FString& RelativePrefix, const FString& Suffix, FString& OutAbsolute, FString& OutError)
{
	OutAbsolute.Reset();
	if (!ValidateRelativePath(RelativePrefix, OutError))
	{
		return false;
	}
	return ResolveUnderRoot(Root, RelativePrefix + Suffix, OutAbsolute, OutError);
}
