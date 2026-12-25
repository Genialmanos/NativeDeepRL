// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"

/**
 * One path policy for every native file operation of the plugin.
 *
 * Callers pass a path relative to a fixed root. The policy rejects, before any resolution:
 * an empty path, an absolute path, a drive letter, a UNC path, a leading '/' or '\', a ':' anywhere,
 * any ".." segment, a reserved Windows device name (CON, PRN, AUX, NUL, COM0-9, LPT0-9, CONIN$,
 * CONOUT$, with or without an extension), a segment that ends with a dot or a space, and a last
 * segment that starts with a dot, such as ".bin", which is a file name with nothing before its extension.
 * '\' is normalized to '/', empty and "." segments are dropped, and the collapsed absolute result
 * must still start with the root directory followed by a separator.
 *
 * The functions never log; they return a human-readable reason in OutError so each caller keeps
 * control of its own log category and severity.
 */
namespace RLPathPolicy
{
	enum class ERoot : uint8
	{
		/** <ProjectSaved>/Models/ */
		SavedModels,
		/** <ProjectSaved>/ */
		Saved,
		/** <Project>/ */
		Project,
	};

	/** Absolute root directory with '/' separators and a trailing '/'. */
	NATIVEDEEPRL_API FString GetRootDirectory(ERoot Root);

	/** Checks a relative path against every rule above without resolving it. */
	NATIVEDEEPRL_API bool ValidateRelativePath(const FString& Relative, FString& OutError);

	/**
	 * Validates Relative and resolves it under Root.
	 *
	 * @param OutAbsolute Absolute path on success, empty on failure.
	 * @return            False, with OutError set, when the path is rejected.
	 */
	NATIVEDEEPRL_API bool ResolveUnderRoot(ERoot Root, const FString& Relative, FString& OutAbsolute, FString& OutError);

	/**
	 * Validates a file prefix on its own, then resolves Prefix + Suffix under Root.
	 * Used by the agents, whose public paths are prefixes that receive algorithm suffixes.
	 * Resolving the concatenated string keeps every accepted prefix pointing at the same file as before.
	 */
	NATIVEDEEPRL_API bool ResolvePrefixedFile(ERoot Root, const FString& RelativePrefix, const FString& Suffix, FString& OutAbsolute, FString& OutError);
}
