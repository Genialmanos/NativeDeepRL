// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Experiment/RLTaskMetrics.h"

#include "Experiment/RLCartPoleTaskMetrics.h"

namespace RLTaskMetricsPrivate
{
	struct FRLTaskMetricsRegistry
	{
		TMap<FName, RLTaskMetrics::FMetricsFactory> Metrics;
		TMap<FName, RLTaskMetrics::FProtocolFactory> Protocols;
	};

	/** The registry, with the plugin's own entries added on first use. */
	FRLTaskMetricsRegistry& RLTaskMetricsGetRegistry()
	{
		static FRLTaskMetricsRegistry Registry;
		static bool bBuiltInsRegistered = false;
		if (!bBuiltInsRegistered)
		{
			bBuiltInsRegistered = true;
			RLCartPoleSwingUpMetrics::RegisterBuiltIns();
		}
		return Registry;
	}

	template <typename ValueType>
	TArray<FName> RLTaskMetricsSortedKeys(const TMap<FName, ValueType>& Map)
	{
		TArray<FName> Names;
		Map.GetKeys(Names);
		Names.Sort(FNameLexicalLess());
		return Names;
	}
}

void RLTaskMetrics::RegisterMetrics(FName Name, FMetricsFactory Factory)
{
	if (!Name.IsNone() && Factory)
	{
		RLTaskMetricsPrivate::RLTaskMetricsGetRegistry().Metrics.Add(Name, MoveTemp(Factory));
	}
}

TSharedPtr<IRLTaskMetrics> RLTaskMetrics::CreateMetrics(FName Name)
{
	const FMetricsFactory* Factory = RLTaskMetricsPrivate::RLTaskMetricsGetRegistry().Metrics.Find(Name);
	return Factory ? (*Factory)() : nullptr;
}

TArray<FName> RLTaskMetrics::GetMetricsNames()
{
	return RLTaskMetricsPrivate::RLTaskMetricsSortedKeys(RLTaskMetricsPrivate::RLTaskMetricsGetRegistry().Metrics);
}

void RLTaskMetrics::RegisterProtocol(FName Name, FProtocolFactory Factory)
{
	if (!Name.IsNone() && Factory)
	{
		RLTaskMetricsPrivate::RLTaskMetricsGetRegistry().Protocols.Add(Name, MoveTemp(Factory));
	}
}

bool RLTaskMetrics::GetProtocolStarts(FName Name, TArray<FRLEvaluationStart>& OutStarts)
{
	const FProtocolFactory* Factory = RLTaskMetricsPrivate::RLTaskMetricsGetRegistry().Protocols.Find(Name);
	if (!Factory)
	{
		return false;
	}
	OutStarts = (*Factory)();
	return true;
}

TArray<FName> RLTaskMetrics::GetProtocolNames()
{
	return RLTaskMetricsPrivate::RLTaskMetricsSortedKeys(RLTaskMetricsPrivate::RLTaskMetricsGetRegistry().Protocols);
}
