import tempfile
import wave
import torch
import numpy as np


def bytes_to_wav(buffer, channels=1, sample_width=2, sample_rate=16000):
    """Converts raw PCM bytes into a temporary WAV file.
    Args:
        buffer: raw PCM bytes
        channels: number of audio channels (default: 1)
        sample_width: number of bytes per sample (default: 2 for 16-bit audio)
        sample_rate: sample rate in Hz (default: 16000) 

    Returns:
        The path to the temporary WAV file.
    """
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
        file_path = temp_file.name
        with wave.open(temp_file, 'wb') as wav_file:
            wav_file.setnchannels(channels)
            wav_file.setsampwidth(sample_width)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(bytes(buffer))
    return file_path


def bytes_to_torch(buffer):
    """Converts raw PCM into a torch tensor
    Args:
        buffer: raw PCM bytes
    Returns:
        A torch tensor representing the audio data.
    """
    audio_int16 = np.frombuffer(buffer, dtype=np.int16)
    audio_float32 = audio_int16.astype(np.float32) / 32768.0
    input_tensor = torch.from_numpy(audio_float32)

    return input_tensor


def extract_audio_array(audio_output):
    """
    Extracts audio chunks from Kokoro TTS output and merges them into a single float32 numpy array.
    """
    chunks = []
    try:
        for item in audio_output:
            if item is not None and len(item) >= 3:
                chunk = item[2]
                if hasattr(chunk, 'numpy'):
                    chunks.append(chunk.cpu().numpy())
                else:
                    chunks.append(chunk)
    except Exception:
        pass

    if not chunks:
        return None

    return np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]