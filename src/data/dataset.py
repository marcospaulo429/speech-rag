import json
import os
import torch
import soundfile as sf
from torch.utils.data import Dataset
from typing import Dict, List, Optional
from pathlib import Path
from collections import defaultdict
from .preprocessing import AudioPreprocessor

class SpeechDataset(Dataset):
    def __init__(
        self, 
        metadata_path: str, 
        audio_dir: str, 
        sample_rate: int = 16000,
        max_audio_length: float = 60.0,
        concatenate_paragraph_audios: bool = True
    ):
        self.audio_dir = Path(audio_dir)
        self.sample_rate = sample_rate
        self.preprocessor = AudioPreprocessor(
            target_sample_rate=sample_rate,
            max_length_seconds=max_audio_length
        )
        self.concatenate_paragraph_audios = concatenate_paragraph_audios
        
        print(f"Loading metadata from {metadata_path}...")
        with open(metadata_path, 'r') as f:
            raw_data = json.load(f)

        self.samples = []
        missing_count = 0
        
        if self.concatenate_paragraph_audios:
            # NOVA LÓGICA: Agrupar áudios por (article_idx, paragraph_idx) e concatenar
            # Format: {article_idx}_{paragraph_idx}_{qa_idx}.wav
            
            for article_idx, article in enumerate(raw_data['data']):
                for para_idx, paragraph in enumerate(article['paragraphs']):
                    context_text = paragraph['context']
                    
                    # Coletar todos os arquivos de áudio para este parágrafo
                    audio_paths = []
                    questions = []
                    
                    for qa_idx, qa in enumerate(paragraph['qas']):
                        question = qa['question']
                        filename = f"{article_idx}_{para_idx}_{qa_idx}.wav"
                        audio_path = self.audio_dir / filename
                        
                        if audio_path.exists():
                            audio_paths.append(str(audio_path))
                            questions.append(question)
                        else:
                            missing_count += 1
                    
                    # Se encontrou pelo menos um arquivo de áudio para este parágrafo
                    if audio_paths:
                        # Usar a primeira pergunta como query (ou podemos usar todas)
                        # Por enquanto, vamos usar a primeira pergunta
                        self.samples.append({
                            "id": f"{article_idx}_{para_idx}",
                            "audio_paths": audio_paths,  # Lista de paths para concatenar
                            "text": context_text,
                            "question": questions[0] if questions else ""  # Primeira pergunta como query
                        })
        else:
            # LÓGICA ANTIGA: Cada arquivo de áudio é uma amostra separada
            for article_idx, article in enumerate(raw_data['data']):
                for para_idx, paragraph in enumerate(article['paragraphs']):
                    context_text = paragraph['context']
                    
                    for qa_idx, qa in enumerate(paragraph['qas']):
                        question = qa['question']
                        
                        filename = f"{article_idx}_{para_idx}_{qa_idx}.wav"
                        audio_path = self.audio_dir / filename
                        
                        if audio_path.exists():
                            self.samples.append({
                                "id": f"{article_idx}_{para_idx}_{qa_idx}",
                                "audio_path": str(audio_path),
                                "text": context_text,
                                "question": question
                            })
                        else:
                            missing_count += 1

        print(f"Matched {len(self.samples)} samples. (Missing/Skipped: {missing_count})")
        
        if len(self.samples) == 0:
            print(f"DEBUG: First expected file was {self.audio_dir}/0_0_0.wav")
            raise ValueError(f"No valid samples found in {audio_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        
        if self.concatenate_paragraph_audios:
            # Concatenar múltiplos áudios
            waveforms = []
            for audio_path in item["audio_paths"]:
                waveform, sr = self.preprocessor.load_audio(audio_path)  # Retorna (waveform, sr)
                waveform = self.preprocessor.resample(waveform, sr)
                # Garantir que está no formato [time] para concatenar
                if waveform.dim() > 1:
                    waveform = waveform.squeeze(0)  # Remove dimensão de canal
                waveforms.append(waveform)
            
            # Concatenar todos os waveforms ao longo da dimensão temporal
            concatenated_waveform = torch.cat(waveforms, dim=0)
            
            # Aplicar trim/pad e normalização
            if concatenated_waveform.dim() == 1:
                concatenated_waveform = concatenated_waveform.unsqueeze(0)
            concatenated_waveform = self.preprocessor.trim_or_pad(concatenated_waveform)
            
            # Normalizar se necessário
            if self.preprocessor.normalize:
                if torch.abs(concatenated_waveform).max() > 0:
                    concatenated_waveform = concatenated_waveform / torch.abs(concatenated_waveform).max()
            
            waveform = concatenated_waveform
        else:
            # Lógica antiga: carregar um único arquivo
            waveform = self.preprocessor.process(item["audio_path"])
        
        return {
            "audio": waveform,
            "text": item["text"],
            "query": item["question"]
        }

def speech_collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    # Filter failed loads
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    
    audios = [item["audio"] for item in batch]
    texts = [item["text"] for item in batch]
    queries = [item["query"] for item in batch]
    
    # Pad Audios
    lengths = torch.tensor([audio.shape[0] for audio in audios])
    max_len = lengths.max().item()
    
    padded_audios = torch.zeros(len(audios), max_len)
    attention_masks = torch.zeros(len(audios), max_len)
    
    for i, audio in enumerate(audios):
        end = audio.shape[0]
        padded_audios[i, :end] = audio
        attention_masks[i, :end] = 1
        
    return {
        "audio": padded_audios,
        "attention_mask": attention_masks,
        "text": texts,
        "query": queries
    }