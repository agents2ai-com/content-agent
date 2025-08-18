import os
import json
from pathlib import Path
from dotenv import load_dotenv

try:
    import ffmpeg  # usa o binário ffmpeg do sistema
except ModuleNotFoundError as e:
    raise SystemExit(
        "Dependência ausente: ffmpeg-python.\n"
        "Execute: uv add ffmpeg-python\n"
        "E instale o binário do ffmpeg no sistema: sudo apt-get install -y ffmpeg"
    ) from e

try:
    from groq import Groq
except ModuleNotFoundError as e:
    raise SystemExit(
        "Dependência ausente: groq.\n"
        "Execute: uv add groq"
    ) from e


def extract_audio_wav(input_video: Path, output_wav: Path, sr: int = 16000) -> None:
    """
    Extrai áudio mono PCM 16kHz para .wav usando ffmpeg (sem MoviePy).
    """
    (
        ffmpeg
        .input(str(input_video))
        .output(str(output_wav), ac=1, ar=sr, format="wav")  # mono, 16kHz
        .overwrite_output()
        .run(quiet=True)
    )


def transcribe_videos_from_folder(base_folder: str = "videos") -> None:
    """
    Varre subpastas de `base_folder`, extrai áudio e transcreve via Groq Whisper,
    salvando um JSON por criador.

    Estrutura esperada:

    @videos/
    ├─ creator_A/
    │   ├─ video1.mp4
    │   └─ video2.mov
    └─ creator_B/
        └─ video3.mp4
    """
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise SystemExit(
            "GROQ_API_KEY não encontrado. Crie um arquivo .env com:\nGROQ_API_KEY=seu_token_aqui"
        )

    client = Groq(api_key=api_key)
    base = Path(base_folder)
    if not base.exists():
        raise SystemExit(f"Pasta '{base_folder}' não encontrada.")

    creators = [p for p in base.iterdir() if p.is_dir()]
    if not creators:
        print(f"Nenhuma subpasta em '{base_folder}'. Nada a transcrever.")
        return

    valid_exts = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}

    for creator_dir in creators:
        print(f"▶ Processando criador: {creator_dir.name}")
        transcripts = []

        for vid in sorted(creator_dir.glob("*")):
            if vid.suffix.lower() not in valid_exts:
                continue

            print(f"  - Extraindo áudio de: {vid.name}")
            wav_path = vid.with_suffix(".wav")

            try:
                extract_audio_wav(vid, wav_path, sr=16000)
            except ffmpeg.Error as e:
                raise SystemExit(
                    "Falha ao executar ffmpeg. Verifique se o binário está instalado:\n"
                    "sudo apt-get install -y ffmpeg"
                ) from e

            # Transcrição via Groq Whisper
            try:
                with open(wav_path, "rb") as f:
                    resp = client.audio.transcriptions.create(
                        file=(wav_path.name, f, "audio/wav"),
                        model="whisper-large-v3",   # ajuste se desejar outro
                        response_format="json",
                        temperature=0.0,
                    )
                text = getattr(resp, "text", "") or (resp.get("text", "") if isinstance(resp, dict) else "")
            finally:
                # limpeza do .wav temporário
                try:
                    wav_path.unlink(missing_ok=True)
                except Exception:
                    pass

            transcripts.append({
                "creator": creator_dir.name,
                "file": vid.name,
                "text": text,
            })

        if transcripts:
            out_file = creator_dir / f"{creator_dir.name}_transcripts.json"
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(transcripts, f, ensure_ascii=False, indent=2)
            print(f"✅ Transcrições salvas em: {out_file}")
        else:
            print(f"⚠ Nenhum vídeo válido encontrado para {creator_dir.name}.")


if __name__ == "__main__":
    # permite: uv run python src/content_agent/batch_transcriber.py
    transcribe_videos_from_folder("videos")
