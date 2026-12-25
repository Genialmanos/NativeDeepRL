// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "IO/RLCheckpointFormat.h"

#include "Misc/Crc.h"

#include <type_traits>

// Unity builds merge anonymous namespaces across translation units, so the helpers live in a
// uniquely named namespace with prefixed names.
namespace RLCheckpointFormatPrivate
{
	const uint8 RLCheckpointMagic[4] = { 'D', 'R', 'L', 'N' };
	const TCHAR* const RLCheckpointTruncated = TEXT("Corrupted data - file is truncated.");

	uint32 RLCheckpointFourCC(const char (&Code)[5])
	{
		return static_cast<uint32>(static_cast<uint8>(Code[0]))
			| (static_cast<uint32>(static_cast<uint8>(Code[1])) << 8)
			| (static_cast<uint32>(static_cast<uint8>(Code[2])) << 16)
			| (static_cast<uint32>(static_cast<uint8>(Code[3])) << 24);
	}

	const uint32 RLChunkMeta = RLCheckpointFourCC("META");
	const uint32 RLChunkHead = RLCheckpointFourCC("HEAD");
	const uint32 RLChunkWeights = RLCheckpointFourCC("WGHT");
	const uint32 RLChunkBiases = RLCheckpointFourCC("BIAS");
	const uint32 RLChunkOptimizer = RLCheckpointFourCC("OPTM");
	const uint32 RLChunkNoisy = RLCheckpointFourCC("NOIS");
	const uint32 RLChunkLayers = RLCheckpointFourCC("LAYR");

	constexpr uint8 RLHeadFlagDueling = 1u << 0;
	constexpr uint8 RLHeadFlagNoisy = 1u << 1;
	constexpr uint8 RLHeadFlagDistributional = 1u << 2;

	FString RLCheckpointFourCCToString(uint32 Code)
	{
		FString Text;
		for (int32 Shift = 0; Shift < 32; Shift += 8)
		{
			const TCHAR Character = static_cast<TCHAR>((Code >> Shift) & 0xFF);
			Text.AppendChar(FChar::IsPrint(Character) ? Character : TEXT('?'));
		}
		return Text;
	}

	/**
	 * Bounds-checked little-endian reader over a byte range. Every count is checked against the
	 * remaining bytes with int64 arithmetic before any allocation.
	 */
	class FRLCheckpointByteReader
	{
	public:
		FRLCheckpointByteReader(const uint8* InData, int64 InSize)
			: Data(InData)
			, Size(InSize)
		{
		}

		int64 Remaining() const { return Size - Offset; }
		int64 Tell() const { return Offset; }

		bool ReadRaw(void* Destination, int64 ByteCount)
		{
			if (ByteCount < 0 || ByteCount > Remaining())
			{
				return false;
			}
			if (ByteCount > 0)
			{
				FMemory::Memcpy(Destination, Data + Offset, static_cast<SIZE_T>(ByteCount));
			}
			Offset += ByteCount;
			return true;
		}

		bool Skip(int64 ByteCount)
		{
			if (ByteCount < 0 || ByteCount > Remaining())
			{
				return false;
			}
			Offset += ByteCount;
			return true;
		}

		const uint8* Current() const { return Data + Offset; }

		bool ReadInt32(int32& OutValue) { return ReadRaw(&OutValue, sizeof(int32)); }
		bool ReadUInt32(uint32& OutValue) { return ReadRaw(&OutValue, sizeof(uint32)); }
		bool ReadUInt64(uint64& OutValue) { return ReadRaw(&OutValue, sizeof(uint64)); }
		bool ReadFloat(float& OutValue) { return ReadRaw(&OutValue, sizeof(float)); }
		bool ReadUInt8(uint8& OutValue) { return ReadRaw(&OutValue, sizeof(uint8)); }

		/** Reads exactly Count raw elements. */
		template <typename ElementType>
		bool ReadElements(TArray<ElementType>& OutValues, int64 Count)
		{
			static_assert(std::is_trivially_copyable_v<ElementType>, "Only raw element arrays are supported.");
			if (Count < 0 || Count > MAX_int32)
			{
				return false;
			}
			const int64 ByteCount = Count * static_cast<int64>(sizeof(ElementType));
			if (ByteCount > Remaining())
			{
				return false;
			}
			OutValues.SetNumUninitialized(static_cast<int32>(Count));
			return ReadRaw(OutValues.GetData(), ByteCount);
		}

		/** Reads an int32 count followed by that many raw elements (the FArchive array layout). */
		template <typename ElementType>
		bool ReadCountedArray(TArray<ElementType>& OutValues)
		{
			int32 Count = 0;
			return ReadInt32(Count) && Count >= 0 && ReadElements(OutValues, Count);
		}

	private:
		const uint8* Data = nullptr;
		int64 Size = 0;
		int64 Offset = 0;
	};

	/** Little-endian byte writer. */
	class FRLCheckpointByteWriter
	{
	public:
		explicit FRLCheckpointByteWriter(TArray<uint8>& InBytes)
			: Bytes(InBytes)
		{
		}

		void WriteRaw(const void* Source, int64 ByteCount)
		{
			if (ByteCount > 0)
			{
				Bytes.Append(static_cast<const uint8*>(Source), static_cast<int32>(ByteCount));
			}
		}

		void WriteInt32(int32 Value) { WriteRaw(&Value, sizeof(Value)); }
		void WriteUInt32(uint32 Value) { WriteRaw(&Value, sizeof(Value)); }
		void WriteUInt64(uint64 Value) { WriteRaw(&Value, sizeof(Value)); }
		void WriteFloat(float Value) { WriteRaw(&Value, sizeof(Value)); }
		void WriteUInt8(uint8 Value) { WriteRaw(&Value, sizeof(Value)); }

		template <typename ElementType>
		void WriteElements(const TArray<ElementType>& Values)
		{
			WriteRaw(Values.GetData(), static_cast<int64>(Values.Num()) * static_cast<int64>(sizeof(ElementType)));
		}

		template <typename ElementType>
		void WriteCountedArray(const TArray<ElementType>& Values)
		{
			WriteInt32(Values.Num());
			WriteElements(Values);
		}

	private:
		TArray<uint8>& Bytes;
	};

	bool RLCheckpointAllFinite(const TArray<float>& Values)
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

	/** Recomputes the per-layer offsets that format 7 does not store. */
	bool RLCheckpointBuildOffsets(FRLNetworkCheckpointData& Data)
	{
		Data.WeightOffsetsPerLayer.Reset();
		Data.BiasOffsetsPerLayer.Reset();
		int64 WeightOffset = 0;
		int64 BiasOffset = 0;
		for (int32 LayerIndex = 0; LayerIndex + 1 < Data.Sizes.Num(); ++LayerIndex)
		{
			if (Data.Sizes[LayerIndex] <= 0 || Data.Sizes[LayerIndex + 1] <= 0)
			{
				return false;
			}
			Data.WeightOffsetsPerLayer.Add(static_cast<int32>(WeightOffset));
			Data.BiasOffsetsPerLayer.Add(static_cast<int32>(BiasOffset));
			WeightOffset += static_cast<int64>(Data.Sizes[LayerIndex]) * static_cast<int64>(Data.Sizes[LayerIndex + 1]);
			BiasOffset += static_cast<int64>(Data.Sizes[LayerIndex + 1]);
			if (WeightOffset > MAX_int32 || BiasOffset > MAX_int32)
			{
				return false;
			}
		}
		return true;
	}

	bool RLParseMetaChunk(FRLCheckpointByteReader& Reader, FRLNetworkCheckpointData& Data, FString& OutError)
	{
		if (!Reader.ReadInt32(Data.NumLayers))
		{
			OutError = TEXT("META chunk is truncated.");
			return false;
		}
		if (Data.NumLayers < 2 || Data.NumLayers > RLCheckpointFormat::MaxLayerCount)
		{
			OutError = FString::Printf(TEXT("META layer count %d is outside [2, %d]."), Data.NumLayers, RLCheckpointFormat::MaxLayerCount);
			return false;
		}
		uint8 OptimizerByte = 0;
		uint8 LossByte = 0;
		uint8 WeightInitByte = 0;
		uint8 HeadFlags = 0;
		if (!Reader.ReadElements(Data.Sizes, Data.NumLayers)
			|| !Reader.ReadElements(Data.Activations, Data.NumLayers - 1)
			|| !Reader.ReadUInt8(OptimizerByte) || !Reader.ReadUInt8(LossByte)
			|| !Reader.ReadFloat(Data.GradientClippingValue) || !Reader.ReadUInt8(WeightInitByte)
			|| !Reader.ReadUInt8(HeadFlags))
		{
			OutError = TEXT("META chunk is truncated.");
			return false;
		}
		if (Reader.Remaining() != 0)
		{
			OutError = TEXT("META chunk has trailing bytes.");
			return false;
		}
		if (OptimizerByte > static_cast<uint8>(ENNOptimizer::Rmsprop))
		{
			OutError = TEXT("Invalid optimizer value.");
			return false;
		}
		if (LossByte > static_cast<uint8>(ENNLossType::Huber_loss))
		{
			OutError = TEXT("Invalid loss type value.");
			return false;
		}
		if (!FMath::IsFinite(Data.GradientClippingValue) || Data.GradientClippingValue <= 0.0f)
		{
			OutError = TEXT("Invalid gradient clipping value.");
			return false;
		}
		if (WeightInitByte > static_cast<uint8>(ENNWeightInit::He))
		{
			OutError = TEXT("Invalid weight initialization value.");
			return false;
		}
		if ((HeadFlags & ~(RLHeadFlagDueling | RLHeadFlagNoisy | RLHeadFlagDistributional)) != 0)
		{
			OutError = TEXT("META has unknown head flags.");
			return false;
		}
		Data.Optimizer = static_cast<ENNOptimizer>(OptimizerByte);
		Data.LossType = static_cast<ENNLossType>(LossByte);
		Data.WeightInitialization = static_cast<ENNWeightInit>(WeightInitByte);
		Data.bDuelingHead = (HeadFlags & RLHeadFlagDueling) != 0;
		Data.bNoisy = (HeadFlags & RLHeadFlagNoisy) != 0;
		Data.bDistributional = (HeadFlags & RLHeadFlagDistributional) != 0;
		return true;
	}

	bool RLParseHeadChunk(FRLCheckpointByteReader& Reader, FRLNetworkCheckpointData& Data, FString& OutError)
	{
		if (!Reader.ReadInt32(Data.NumAtoms) || !Reader.ReadFloat(Data.DistVMin) || !Reader.ReadFloat(Data.DistVMax)
			|| !Reader.ReadFloat(Data.NoisySigma0) || Reader.Remaining() != 0)
		{
			OutError = TEXT("HEAD chunk has the wrong size.");
			return false;
		}
		if (!FMath::IsFinite(Data.NoisySigma0) || Data.NoisySigma0 < 0.0f)
		{
			OutError = TEXT("Invalid noisy network metadata.");
			return false;
		}
		return true;
	}

	bool RLParseFloatChunk(FRLCheckpointByteReader& Reader, TArray<float>& OutValues, const TCHAR* Name, FString& OutError)
	{
		if (Reader.Remaining() % static_cast<int64>(sizeof(float)) != 0
			|| !Reader.ReadElements(OutValues, Reader.Remaining() / static_cast<int64>(sizeof(float))))
		{
			OutError = FString::Printf(TEXT("%s chunk length is not a whole number of floats."), Name);
			return false;
		}
		return true;
	}

	bool RLParseOptimizerChunk(FRLCheckpointByteReader& Reader, FRLNetworkCheckpointData& Data, FString& OutError)
	{
		if (!Reader.ReadInt32(Data.OptimizerStep)
			|| !Reader.ReadCountedArray(Data.MomentumWeights) || !Reader.ReadCountedArray(Data.MomentumBiases)
			|| !Reader.ReadCountedArray(Data.VelocityWeights) || !Reader.ReadCountedArray(Data.VelocityBiases)
			|| Reader.Remaining() != 0)
		{
			OutError = TEXT("OPTM chunk is malformed.");
			return false;
		}
		return true;
	}

	bool RLParseNoisyChunk(FRLCheckpointByteReader& Reader, FRLNetworkCheckpointData& Data, FString& OutError)
	{
		if (!Reader.ReadCountedArray(Data.NoisySigmaWeights) || !Reader.ReadCountedArray(Data.NoisySigmaBiases)
			|| !Reader.ReadCountedArray(Data.MomentumNoisySigmaWeights) || !Reader.ReadCountedArray(Data.MomentumNoisySigmaBiases)
			|| !Reader.ReadCountedArray(Data.VelocityNoisySigmaWeights) || !Reader.ReadCountedArray(Data.VelocityNoisySigmaBiases)
			|| Reader.Remaining() != 0)
		{
			OutError = TEXT("NOIS chunk is malformed.");
			return false;
		}
		return true;
	}

	void RLWriteChunk(FRLCheckpointByteWriter& Writer, uint32 Code, uint32 Flags, const TArray<uint8>& Payload)
	{
		Writer.WriteUInt32(Code);
		Writer.WriteUInt32(Flags);
		Writer.WriteUInt64(static_cast<uint64>(Payload.Num()));
		Writer.WriteUInt32(FCrc::MemCrc32(Payload.GetData(), Payload.Num()));
		Writer.WriteElements(Payload);
	}
}

bool RLCheckpointFormat::HasContainerMagic(const TArray<uint8>& Bytes)
{
	return Bytes.Num() >= 4 && FMemory::Memcmp(Bytes.GetData(), RLCheckpointFormatPrivate::RLCheckpointMagic, 4) == 0;
}

bool RLCheckpointFormat::WriteContainer(const FRLNetworkCheckpointData& Data, ERLNetworkKind Kind,
	TArray<uint8>& OutBytes, FString& OutError)
{
	using namespace RLCheckpointFormatPrivate;
	OutBytes.Reset();
	if (Kind != ERLNetworkKind::Dense)
	{
		OutError = TEXT("only dense networks can be written");
		return false;
	}
	if (Data.Sizes.Num() != Data.NumLayers || Data.Activations.Num() != Data.NumLayers - 1)
	{
		OutError = TEXT("inconsistent layer description");
		return false;
	}

	TArray<uint8> Meta;
	{
		FRLCheckpointByteWriter Writer(Meta);
		Writer.WriteInt32(Data.NumLayers);
		Writer.WriteElements(Data.Sizes);
		Writer.WriteElements(Data.Activations);
		Writer.WriteUInt8(static_cast<uint8>(Data.Optimizer));
		Writer.WriteUInt8(static_cast<uint8>(Data.LossType));
		Writer.WriteFloat(Data.GradientClippingValue);
		Writer.WriteUInt8(static_cast<uint8>(Data.WeightInitialization));
		Writer.WriteUInt8(static_cast<uint8>((Data.bDuelingHead ? RLHeadFlagDueling : 0)
			| (Data.bNoisy ? RLHeadFlagNoisy : 0)
			| (Data.bDistributional ? RLHeadFlagDistributional : 0)));
	}
	TArray<uint8> Head;
	{
		FRLCheckpointByteWriter Writer(Head);
		Writer.WriteInt32(Data.NumAtoms);
		Writer.WriteFloat(Data.DistVMin);
		Writer.WriteFloat(Data.DistVMax);
		Writer.WriteFloat(Data.NoisySigma0);
	}
	TArray<uint8> Weights;
	FRLCheckpointByteWriter(Weights).WriteElements(Data.FlatWeights);
	TArray<uint8> Biases;
	FRLCheckpointByteWriter(Biases).WriteElements(Data.FlatBiases);
	TArray<uint8> OptimizerState;
	{
		FRLCheckpointByteWriter Writer(OptimizerState);
		Writer.WriteInt32(Data.OptimizerStep);
		Writer.WriteCountedArray(Data.MomentumWeights);
		Writer.WriteCountedArray(Data.MomentumBiases);
		Writer.WriteCountedArray(Data.VelocityWeights);
		Writer.WriteCountedArray(Data.VelocityBiases);
	}
	TArray<uint8> Noisy;
	if (Data.bNoisy)
	{
		FRLCheckpointByteWriter Writer(Noisy);
		Writer.WriteCountedArray(Data.NoisySigmaWeights);
		Writer.WriteCountedArray(Data.NoisySigmaBiases);
		Writer.WriteCountedArray(Data.MomentumNoisySigmaWeights);
		Writer.WriteCountedArray(Data.MomentumNoisySigmaBiases);
		Writer.WriteCountedArray(Data.VelocityNoisySigmaWeights);
		Writer.WriteCountedArray(Data.VelocityNoisySigmaBiases);
	}

	const int64 PayloadBytes = static_cast<int64>(Meta.Num()) + Head.Num() + Weights.Num() + Biases.Num()
		+ OptimizerState.Num() + Noisy.Num();
	if (PayloadBytes + 1024 > MAX_int32)
	{
		OutError = TEXT("network is too large for a checkpoint file");
		return false;
	}

	FRLCheckpointByteWriter Writer(OutBytes);
	Writer.WriteRaw(RLCheckpointMagic, 4);
	Writer.WriteInt32(CurrentVersion);
	Writer.WriteUInt32(0u);
	Writer.WriteUInt8(static_cast<uint8>(Kind));
	Writer.WriteUInt32(Data.bNoisy ? 6u : 5u);
	RLWriteChunk(Writer, RLChunkMeta, ChunkFlagRequired, Meta);
	RLWriteChunk(Writer, RLChunkHead, ChunkFlagRequired, Head);
	RLWriteChunk(Writer, RLChunkWeights, ChunkFlagRequired, Weights);
	RLWriteChunk(Writer, RLChunkBiases, ChunkFlagRequired, Biases);
	// Every chunk this writer emits is Required, so a corrupted chunk code is refused rather than skipped.
	RLWriteChunk(Writer, RLChunkOptimizer, ChunkFlagRequired, OptimizerState);
	if (Data.bNoisy)
	{
		RLWriteChunk(Writer, RLChunkNoisy, ChunkFlagRequired, Noisy);
	}
	return true;
}

bool RLCheckpointFormat::ParseContainer(const TArray<uint8>& Bytes, FRLNetworkCheckpointData& OutData, FString& OutError)
{
	using namespace RLCheckpointFormatPrivate;
	OutData = FRLNetworkCheckpointData();
	FRLCheckpointByteReader Reader(Bytes.GetData(), Bytes.Num());

	uint8 Magic[4] = {};
	int32 Version = 0;
	uint32 Flags = 0;
	uint8 KindByte = 0;
	uint32 ChunkCount = 0;
	if (!Reader.ReadRaw(Magic, 4) || !Reader.ReadInt32(Version) || !Reader.ReadUInt32(Flags)
		|| !Reader.ReadUInt8(KindByte) || !Reader.ReadUInt32(ChunkCount))
	{
		OutError = RLCheckpointTruncated;
		return false;
	}
	if (FMemory::Memcmp(Magic, RLCheckpointMagic, 4) != 0)
	{
		OutError = TEXT("Not a checkpoint container.");
		return false;
	}
	if (Version != CurrentVersion)
	{
		OutError = FString::Printf(TEXT("Unsupported container version %d; this build reads version %d."), Version, CurrentVersion);
		return false;
	}
	if (Flags != 0)
	{
		OutError = FString::Printf(TEXT("Unknown container flags 0x%08X."), Flags);
		return false;
	}
	if (KindByte == static_cast<uint8>(ERLNetworkKind::Conv2D) || KindByte == static_cast<uint8>(ERLNetworkKind::Recurrent))
	{
		OutError = FString::Printf(TEXT("Network kind %u is not supported by UNeuralNetwork."), KindByte);
		return false;
	}
	if (KindByte != static_cast<uint8>(ERLNetworkKind::Dense))
	{
		OutError = FString::Printf(TEXT("Unknown network kind %u."), KindByte);
		return false;
	}
	if (ChunkCount > MaxChunkCount)
	{
		OutError = FString::Printf(TEXT("Chunk count %u exceeds the bound %u."), ChunkCount, MaxChunkCount);
		return false;
	}

	TSet<uint32> SeenChunks;
	for (uint32 ChunkIndex = 0; ChunkIndex < ChunkCount; ++ChunkIndex)
	{
		uint32 Code = 0;
		uint32 ChunkFlags = 0;
		uint64 Length = 0;
		uint32 StoredCrc = 0;
		if (!Reader.ReadUInt32(Code) || !Reader.ReadUInt32(ChunkFlags) || !Reader.ReadUInt64(Length) || !Reader.ReadUInt32(StoredCrc))
		{
			OutError = RLCheckpointTruncated;
			return false;
		}
		const FString CodeText = RLCheckpointFourCCToString(Code);
		if ((ChunkFlags & ~ChunkFlagRequired) != 0)
		{
			OutError = FString::Printf(TEXT("Chunk %s has unknown flags 0x%08X."), *CodeText, ChunkFlags);
			return false;
		}
		if (Length > static_cast<uint64>(Reader.Remaining()))
		{
			OutError = FString::Printf(TEXT("Chunk %s length %llu exceeds the remaining %lld bytes."), *CodeText, Length, Reader.Remaining());
			return false;
		}
		bool bAlreadySeen = false;
		SeenChunks.Add(Code, &bAlreadySeen);
		if (bAlreadySeen)
		{
			OutError = FString::Printf(TEXT("Duplicate chunk %s."), *CodeText);
			return false;
		}
		const uint8* Payload = Reader.Current();
		const int64 PayloadLength = static_cast<int64>(Length);
		Reader.Skip(PayloadLength);
		if (FCrc::MemCrc32(Payload, static_cast<int32>(PayloadLength)) != StoredCrc)
		{
			OutError = FString::Printf(TEXT("Chunk %s fails its CRC check."), *CodeText);
			return false;
		}

		FRLCheckpointByteReader ChunkReader(Payload, PayloadLength);
		bool bParsed = true;
		if (Code == RLChunkMeta)
		{
			bParsed = RLParseMetaChunk(ChunkReader, OutData, OutError);
		}
		else if (Code == RLChunkHead)
		{
			bParsed = RLParseHeadChunk(ChunkReader, OutData, OutError);
		}
		else if (Code == RLChunkWeights)
		{
			bParsed = RLParseFloatChunk(ChunkReader, OutData.FlatWeights, TEXT("WGHT"), OutError);
		}
		else if (Code == RLChunkBiases)
		{
			bParsed = RLParseFloatChunk(ChunkReader, OutData.FlatBiases, TEXT("BIAS"), OutError);
		}
		else if (Code == RLChunkOptimizer)
		{
			bParsed = RLParseOptimizerChunk(ChunkReader, OutData, OutError);
		}
		else if (Code == RLChunkNoisy)
		{
			bParsed = RLParseNoisyChunk(ChunkReader, OutData, OutError);
		}
		else if (Code == RLChunkLayers)
		{
			OutError = TEXT("LAYR layer descriptors are not valid in a dense network.");
			bParsed = false;
		}
		else if ((ChunkFlags & ChunkFlagRequired) != 0)
		{
			OutError = FString::Printf(TEXT("Unknown required chunk %s."), *CodeText);
			bParsed = false;
		}
		// An unknown optional chunk is skipped.
		if (!bParsed)
		{
			return false;
		}
	}
	if (Reader.Remaining() != 0)
	{
		OutError = FString::Printf(TEXT("%lld bytes follow the last chunk."), Reader.Remaining());
		return false;
	}

	for (const uint32 Mandatory : { RLChunkMeta, RLChunkHead, RLChunkWeights, RLChunkBiases })
	{
		if (!SeenChunks.Contains(Mandatory))
		{
			OutError = FString::Printf(TEXT("Missing mandatory chunk %s."), *RLCheckpointFourCCToString(Mandatory));
			return false;
		}
	}
	if (OutData.bNoisy != SeenChunks.Contains(RLChunkNoisy))
	{
		OutError = OutData.bNoisy ? TEXT("Missing mandatory chunk NOIS.") : TEXT("NOIS chunk in a network without noisy layers.");
		return false;
	}
	if (!SeenChunks.Contains(RLChunkOptimizer)
		&& (OutData.Optimizer == ENNOptimizer::Adam || OutData.Optimizer == ENNOptimizer::Rmsprop))
	{
		// No optimizer state stored: the moments start from zero, as for format 1.
		OutData.MomentumWeights.SetNumZeroed(OutData.FlatWeights.Num());
		OutData.MomentumBiases.SetNumZeroed(OutData.FlatBiases.Num());
		OutData.VelocityWeights.SetNumZeroed(OutData.FlatWeights.Num());
		OutData.VelocityBiases.SetNumZeroed(OutData.FlatBiases.Num());
		// The noisy moments belong to NOIS and are kept as stored there.
	}
	if (!RLCheckpointBuildOffsets(OutData))
	{
		OutError = TEXT("Corrupted parameter layout.");
		return false;
	}
	OutData.FormatVersion = CurrentVersion;
	return true;
}

bool RLCheckpointFormat::ParseLegacy(const TArray<uint8>& Bytes, FRLNetworkCheckpointData& Out, FString& OutError)
{
	using namespace RLCheckpointFormatPrivate;
	Out = FRLNetworkCheckpointData();
	FRLCheckpointByteReader Reader(Bytes.GetData(), Bytes.Num());

	int32 Version = 0;
	if (!Reader.ReadInt32(Version))
	{
		OutError = RLCheckpointTruncated;
		return false;
	}
	if (Version < 1 || Version > 6)
	{
		OutError = FString::Printf(TEXT("Incompatible model version. Expected 1 to 6, Got %d"), Version);
		return false;
	}
	Out.FormatVersion = Version;

	uint8 OptimizerByte = 0;
	if (!Reader.ReadInt32(Out.NumLayers) || !Reader.ReadCountedArray(Out.Sizes) || !Reader.ReadCountedArray(Out.Activations)
		|| !Reader.ReadUInt8(OptimizerByte))
	{
		OutError = RLCheckpointTruncated;
		return false;
	}
	if (OptimizerByte > static_cast<uint8>(ENNOptimizer::Rmsprop))
	{
		OutError = TEXT("Invalid optimizer value.");
		return false;
	}
	Out.Optimizer = static_cast<ENNOptimizer>(OptimizerByte);

	if (Version >= 2)
	{
		uint8 LossTypeByte = 0;
		if (!Reader.ReadUInt8(LossTypeByte))
		{
			OutError = RLCheckpointTruncated;
			return false;
		}
		if (LossTypeByte > static_cast<uint8>(ENNLossType::Huber_loss))
		{
			OutError = TEXT("Invalid loss type value.");
			return false;
		}
		Out.LossType = static_cast<ENNLossType>(LossTypeByte);
		if (!Reader.ReadFloat(Out.GradientClippingValue))
		{
			OutError = RLCheckpointTruncated;
			return false;
		}
		if (!FMath::IsFinite(Out.GradientClippingValue) || Out.GradientClippingValue <= 0.0f)
		{
			OutError = TEXT("Invalid gradient clipping value.");
			return false;
		}
	}
	if (Version >= 6)
	{
		uint8 WeightInitializationByte = 0;
		if (!Reader.ReadUInt8(WeightInitializationByte))
		{
			OutError = RLCheckpointTruncated;
			return false;
		}
		if (WeightInitializationByte > static_cast<uint8>(ENNWeightInit::He))
		{
			OutError = TEXT("Invalid weight initialization value.");
			return false;
		}
		Out.WeightInitialization = static_cast<ENNWeightInit>(WeightInitializationByte);
	}
	if (Version >= 3)
	{
		uint8 DuelingByte = 0;
		if (!Reader.ReadUInt8(DuelingByte))
		{
			OutError = RLCheckpointTruncated;
			return false;
		}
		if (DuelingByte > 1)
		{
			OutError = TEXT("Invalid dueling head flag.");
			return false;
		}
		Out.bDuelingHead = DuelingByte != 0;
	}
	if (Version >= 4)
	{
		uint8 NoisyByte = 0;
		if (!Reader.ReadUInt8(NoisyByte) || !Reader.ReadFloat(Out.NoisySigma0))
		{
			OutError = RLCheckpointTruncated;
			return false;
		}
		if (NoisyByte > 1 || !FMath::IsFinite(Out.NoisySigma0) || Out.NoisySigma0 < 0.0f)
		{
			OutError = TEXT("Invalid noisy network metadata.");
			return false;
		}
		Out.bNoisy = NoisyByte != 0;
	}
	if (Version >= 5)
	{
		uint8 DistributionalByte = 0;
		if (!Reader.ReadUInt8(DistributionalByte) || !Reader.ReadInt32(Out.NumAtoms)
			|| !Reader.ReadFloat(Out.DistVMin) || !Reader.ReadFloat(Out.DistVMax))
		{
			OutError = RLCheckpointTruncated;
			return false;
		}
		if (DistributionalByte > 1)
		{
			OutError = TEXT("Invalid distributional metadata.");
			return false;
		}
		Out.bDistributional = DistributionalByte != 0;
	}

	if (!Reader.ReadCountedArray(Out.FlatWeights) || !Reader.ReadCountedArray(Out.WeightOffsetsPerLayer)
		|| !Reader.ReadCountedArray(Out.FlatBiases) || !Reader.ReadCountedArray(Out.BiasOffsetsPerLayer))
	{
		OutError = RLCheckpointTruncated;
		return false;
	}

	if (Version >= 2)
	{
		if (!Reader.ReadCountedArray(Out.MomentumWeights) || !Reader.ReadCountedArray(Out.MomentumBiases)
			|| !Reader.ReadCountedArray(Out.VelocityWeights) || !Reader.ReadCountedArray(Out.VelocityBiases)
			|| !Reader.ReadInt32(Out.OptimizerStep))
		{
			OutError = RLCheckpointTruncated;
			return false;
		}
	}
	else if (Out.Optimizer == ENNOptimizer::Adam || Out.Optimizer == ENNOptimizer::Rmsprop)
	{
		// Version 1 stored no optimizer state: the moments start from zero.
		Out.MomentumWeights.SetNumZeroed(Out.FlatWeights.Num());
		Out.MomentumBiases.SetNumZeroed(Out.FlatBiases.Num());
		Out.VelocityWeights.SetNumZeroed(Out.FlatWeights.Num());
		Out.VelocityBiases.SetNumZeroed(Out.FlatBiases.Num());
	}

	if (Version >= 4)
	{
		if (!Reader.ReadCountedArray(Out.NoisySigmaWeights) || !Reader.ReadCountedArray(Out.NoisySigmaBiases)
			|| !Reader.ReadCountedArray(Out.MomentumNoisySigmaWeights) || !Reader.ReadCountedArray(Out.MomentumNoisySigmaBiases)
			|| !Reader.ReadCountedArray(Out.VelocityNoisySigmaWeights) || !Reader.ReadCountedArray(Out.VelocityNoisySigmaBiases))
		{
			OutError = RLCheckpointTruncated;
			return false;
		}
	}
	// Trailing bytes are ignored, as the original FArchive-based loader did.
	return true;
}

bool RLCheckpointFormat::Validate(const FRLNetworkCheckpointData& C, FString& OutError)
{
	using namespace RLCheckpointFormatPrivate;
	if (C.NumLayers < 2 || C.NumLayers != C.Sizes.Num() || C.Activations.Num() != C.NumLayers - 1)
	{
		OutError = TEXT("Corrupted data - structure mismatch after loading.");
		return false;
	}
	for (const int32 LayerSize : C.Sizes)
	{
		if (LayerSize <= 0)
		{
			OutError = TEXT("Corrupted data - non-positive layer size.");
			return false;
		}
	}
	for (const ENNActivationFunction Activation : C.Activations)
	{
		if (static_cast<uint8>(Activation) > static_cast<uint8>(ENNActivationFunction::Linear))
		{
			OutError = TEXT("Corrupted data - unknown activation function.");
			return false;
		}
	}
	if (C.bDistributional
		&& (C.NumAtoms < 2 || C.NumAtoms > MaxAtomCount
			|| !FMath::IsFinite(C.DistVMin) || !FMath::IsFinite(C.DistVMax) || C.DistVMax <= C.DistVMin))
	{
		OutError = TEXT("Invalid distributional support.");
		return false;
	}
	const int32 OutputUnits = C.Sizes.Last();
	if ((C.bDuelingHead && !C.bDistributional && OutputUnits < 2)
		|| (C.bDistributional
			&& ((OutputUnits % C.NumAtoms) != 0 || (OutputUnits / C.NumAtoms) < (C.bDuelingHead ? 2 : 1))))
	{
		OutError = TEXT("Corrupted data - structure mismatch after loading.");
		return false;
	}

	// int64 products, bounded by the int32 parameter limit that InitializeNetwork enforces.
	int64 ExpectedWeightCount = 0;
	int64 ExpectedBiasCount = 0;
	bool bOffsetsAreValid = C.WeightOffsetsPerLayer.Num() == C.NumLayers - 1
		&& C.BiasOffsetsPerLayer.Num() == C.NumLayers - 1;
	for (int32 LayerIndex = 0; bOffsetsAreValid && LayerIndex < C.NumLayers - 1; ++LayerIndex)
	{
		bOffsetsAreValid = static_cast<int64>(C.WeightOffsetsPerLayer[LayerIndex]) == ExpectedWeightCount
			&& static_cast<int64>(C.BiasOffsetsPerLayer[LayerIndex]) == ExpectedBiasCount;
		ExpectedWeightCount += static_cast<int64>(C.Sizes[LayerIndex]) * static_cast<int64>(C.Sizes[LayerIndex + 1]);
		ExpectedBiasCount += static_cast<int64>(C.Sizes[LayerIndex + 1]);
		bOffsetsAreValid = bOffsetsAreValid && ExpectedWeightCount <= MAX_int32 && ExpectedBiasCount <= MAX_int32;
	}
	if (!bOffsetsAreValid
		|| static_cast<int64>(C.FlatWeights.Num()) != ExpectedWeightCount
		|| static_cast<int64>(C.FlatBiases.Num()) != ExpectedBiasCount)
	{
		OutError = TEXT("Corrupted parameter layout.");
		return false;
	}

	const bool bOptimizerStateIsValid = C.OptimizerStep >= 0
		&& (C.Optimizer == ENNOptimizer::SGD
			|| (C.MomentumWeights.Num() == C.FlatWeights.Num()
				&& C.MomentumBiases.Num() == C.FlatBiases.Num()
				&& C.VelocityWeights.Num() == C.FlatWeights.Num()
				&& C.VelocityBiases.Num() == C.FlatBiases.Num()));
	if (!bOptimizerStateIsValid)
	{
		OutError = TEXT("Corrupted optimizer state.");
		return false;
	}

	const bool bNoisyParamsAreValid = C.bNoisy
		? (C.NoisySigmaWeights.Num() == C.FlatWeights.Num() && C.NoisySigmaBiases.Num() == C.FlatBiases.Num())
		: (C.NoisySigmaWeights.IsEmpty() && C.NoisySigmaBiases.IsEmpty());
	const bool bNoisyOptimizerStateIsValid = !C.bNoisy
		? (C.MomentumNoisySigmaWeights.IsEmpty() && C.MomentumNoisySigmaBiases.IsEmpty()
			&& C.VelocityNoisySigmaWeights.IsEmpty() && C.VelocityNoisySigmaBiases.IsEmpty())
		: (C.Optimizer == ENNOptimizer::SGD
			|| (C.MomentumNoisySigmaWeights.Num() == C.NoisySigmaWeights.Num()
				&& C.MomentumNoisySigmaBiases.Num() == C.NoisySigmaBiases.Num()
				&& C.VelocityNoisySigmaWeights.Num() == C.NoisySigmaWeights.Num()
				&& C.VelocityNoisySigmaBiases.Num() == C.NoisySigmaBiases.Num()));
	if (!bNoisyParamsAreValid || !bNoisyOptimizerStateIsValid)
	{
		OutError = TEXT("Corrupted noisy network parameters or optimizer state.");
		return false;
	}

	// Optimizer moments are not checked: an unclipped gradient can legitimately saturate them.
	if (!RLCheckpointAllFinite(C.FlatWeights) || !RLCheckpointAllFinite(C.FlatBiases)
		|| !RLCheckpointAllFinite(C.NoisySigmaWeights) || !RLCheckpointAllFinite(C.NoisySigmaBiases))
	{
		OutError = TEXT("Corrupted data - non-finite parameter.");
		return false;
	}
	return true;
}

bool RLCheckpointFormat::Parse(const TArray<uint8>& Bytes, FRLNetworkCheckpointData& OutData, FString& OutError)
{
	// The magic is checked first: a legacy file starts with its int32 version (1 to 6), so its first
	// byte can never be 'D'.
	const bool bParsed = HasContainerMagic(Bytes)
		? ParseContainer(Bytes, OutData, OutError)
		: ParseLegacy(Bytes, OutData, OutError);
	return bParsed && Validate(OutData, OutError);
}
