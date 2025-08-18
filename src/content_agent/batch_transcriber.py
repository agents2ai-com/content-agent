import os
import json
from pathlib import Path
from groq import Groq
from moviepy.editor import VideoFileClip
from dotenv import load_dotenv

def transcribe_videos_from_folder(base_folder: str = "videos"):
    """
    Extracts audio from videos in subdirectories of a base folder,
    transcribes them using Groq's Whisper API, and saves the results
    to a JSON file. It loads the GROQ_API_KEY from a .env file.

    The structure expected is:
    @videos/
    ├── creator_A/
    │   ├── video1.mp4
    │   └── video2.mov
    └── creator_B/
        └── video3.mp4

    The output JSON will be structured as:
    {
        "creator_A": [
            { "video": "video1.mp4", "transcription": "..." },
            { "video": "video2.mov", "transcription": "..." }
        ],
        "creator_B": [ ... ]
    }

    Args:
        base_folder (str): The path to the main folder containing creator subfolders.
    """
    load_dotenv()
    client = Groq() # API key is read automatically from GROQ_API_KEY env var
    project_root = Path(__file__).resolve().parent.parent.parent
    video_root = project_root / base_folder
    output_file = project_root / "transcriptions.json"
    all_transcriptions = {}

    if not video_root.is_dir():
        print(f"Error: Directory '{base_folder}' not found.")
        return

    # Iterate through creator folders (e.g., @videos/creator_A)
    for creator_dir in video_root.iterdir():
        if not creator_dir.is_dir():
            continue

        creator_name = creator_dir.name
        all_transcriptions[creator_name] = []
        print(f"\nProcessing videos for creator: {creator_name}...")

        # Iterate through video files in the creator's folder
        for video_path in creator_dir.iterdir():
            if video_path.suffix.lower() in ['.mp4', '.mov', '.avi', '.mkv']:
                temp_audio_path = video_path.with_suffix(".mp3")
                try:
                    print(f"  - Processing {video_path.name}...")
                    # Extract audio
                    with VideoFileClip(str(video_path)) as video_clip:
                        if video_clip.audio is None:
                            print(f"    - ⚠️  Skipping: No audio track found.")
                            continue
                        video_clip.audio.write_audiofile(str(temp_audio_path), logger=None)

                    # Transcribe with Groq
                    print(f"    - Transcribing audio...")
                    with open(temp_audio_path, "rb") as audio_file:
                        transcription = client.audio.transcriptions.create(
                            file=(temp_audio_path.name, audio_file.read()),
                            model="whisper-large-v3"
                        )
                        result = {"video": video_path.name, "transcription": transcription.text}
                        all_transcriptions[creator_name].append(result)
                        print(f"    - ✅ Transcription successful.")
                except Exception as e:
                    print(f"    - ❌ Error processing {video_path.name}: {e}")
                finally:
                    # Clean up temporary audio file
                    if temp_audio_path.exists():
                        temp_audio_path.unlink()

    # Save all transcriptions to a single JSON file
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_transcriptions, f, ensure_ascii=False, indent=2)

    print(f"\n✅ All transcriptions saved to {output_file}")

if __name__ == "__main__":
    transcribe_videos_from_folder()
