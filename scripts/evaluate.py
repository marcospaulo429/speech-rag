"""Evaluation script for Speech RAG Retrieval"""

import argparse
import yaml
import torch
import json
import os
from pathlib import Path
from typing import Dict, List
import numpy as np
import faiss
from tqdm import tqdm
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import TextEncoder, SpeechEncoder, SpeechAdapter
from src.inference import SpeechRetriever
from src.data.preprocessing import AudioPreprocessor


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def concatenate_paragraph_audios(
    audio_paths: List[str],
    preprocessor: AudioPreprocessor
) -> torch.Tensor:
    """
    Concatena múltiplos áudios de um parágrafo em um único tensor.
    
    Args:
        audio_paths: Lista de caminhos para arquivos de áudio
        preprocessor: AudioPreprocessor para carregar e processar áudios
    
    Returns:
        Tensor concatenado e processado
    """
    waveforms = []
    for audio_path in audio_paths:
        waveform, sr = preprocessor.load_audio(audio_path)
        waveform = preprocessor.resample(waveform, sr)
        # Garantir formato [time] para concatenar
        if waveform.dim() > 1:
            waveform = waveform.squeeze(0)
        waveforms.append(waveform)
    
    # Concatenar todos os waveforms ao longo da dimensão temporal
    concatenated_waveform = torch.cat(waveforms, dim=0)
    
    # Aplicar trim/pad e normalização
    if concatenated_waveform.dim() == 1:
        concatenated_waveform = concatenated_waveform.unsqueeze(0)
    concatenated_waveform = preprocessor.trim_or_pad(concatenated_waveform)
    
    # Normalizar se necessário
    if preprocessor.normalize:
        if torch.abs(concatenated_waveform).max() > 0:
            concatenated_waveform = concatenated_waveform / torch.abs(concatenated_waveform).max()
    
    return concatenated_waveform


def build_index_from_paragraphs(
    retriever: SpeechRetriever,
    metadata_path: str,
    audio_dir: str,
    max_audio_length: float = 120.0,
    sample_rate: int = 16000
) -> Dict[str, str]:
    """
    Constrói índice FAISS agrupando áudios por parágrafo e concatenando.
    
    Args:
        retriever: SpeechRetriever instanciado
        metadata_path: Caminho para JSON com metadados
        audio_dir: Diretório com arquivos de áudio
        max_audio_length: Duração máxima do áudio concatenado
        sample_rate: Taxa de amostragem
    
    Returns:
        Dict mapeando paragraph_id -> caminho representativo
    """
    print(f"Building index from paragraphs (concatenating audios)...")
    print(f"  Metadata: {metadata_path}")
    print(f"  Audio directory: {audio_dir}")
    
    # Carregar metadados
    with open(metadata_path, 'r') as f:
        raw_data = json.load(f)
    
    # Criar preprocessor
    preprocessor = AudioPreprocessor(
        target_sample_rate=sample_rate,
        max_length_seconds=max_audio_length,
        normalize=True
    )
    
    audio_dir_path = Path(audio_dir)
    paragraph_to_path = {}  # paragraph_id -> caminho representativo
    paragraph_embeddings = []
    paragraph_metadata = []
    
    retriever.adapter.eval()
    retriever.speech_encoder.eval()
    
    total_paragraphs = 0
    processed_paragraphs = 0
    
    with torch.no_grad():
        for article_idx, article in enumerate(raw_data['data']):
            for para_idx, paragraph in enumerate(article['paragraphs']):
                total_paragraphs += 1
                paragraph_id = f"{article_idx}_{para_idx}"
                
                # Coletar todos os áudios deste parágrafo
                paragraph_audio_paths = []
                for qa_idx in range(len(paragraph['qas'])):
                    filename = f"{article_idx}_{para_idx}_{qa_idx}.wav"
                    audio_path = audio_dir_path / filename
                    
                    if audio_path.exists():
                        paragraph_audio_paths.append(str(audio_path.resolve()))
                
                # Se não houver áudios, pular
                if not paragraph_audio_paths:
                    continue
                
                # Concatenar áudios do parágrafo
                try:
                    concatenated_waveform = concatenate_paragraph_audios(
                        paragraph_audio_paths,
                        preprocessor
                    )
                except Exception as e:
                    print(f"  WARNING: Failed to concatenate paragraph {paragraph_id}: {e}")
                    continue
                
                # Gerar embedding
                # O speech_encoder.encode() aceita tensor e chama preprocess_audio internamente
                # preprocess_audio retorna (samples,), então passamos o tensor já processado
                waveform_tensor = concatenated_waveform.to(retriever.device)
                
                # encode() vai chamar preprocess_audio() que aceita tensor
                # Como já está processado (resampled, trimmed/padded, normalized),
                # o preprocess_audio só vai verificar formato e retornar
                speech_reprs = retriever.speech_encoder.encode(
                    waveform_tensor,
                    device=retriever.device
                )
                # speech_reprs tem shape (batch_size, seq_len, hidden_size)
                audio_embedding = retriever.adapter(speech_reprs)
                # adapter retorna (batch_size, output_dim) após pooling temporal
                
                # Remover dimensão de batch se necessário: (1, dim) -> (dim,)
                if len(audio_embedding.shape) > 1:
                    audio_embedding = audio_embedding.squeeze(0)
                
                paragraph_embeddings.append(audio_embedding.cpu().numpy())
                
                # Usar o primeiro áudio como caminho representativo
                representative_path = paragraph_audio_paths[0]
                paragraph_to_path[paragraph_id] = representative_path
                paragraph_metadata.append({
                    "paragraph_id": paragraph_id,
                    "audio_paths": paragraph_audio_paths,
                    "representative_path": representative_path
                })
                
                processed_paragraphs += 1
                
                if processed_paragraphs % 10 == 0:
                    print(f"  Processed {processed_paragraphs}/{total_paragraphs} paragraphs...")
    
    if not paragraph_embeddings:
        raise ValueError("No paragraph embeddings were created. Check audio files and paths.")
    
    # Stack embeddings
    all_embeddings = np.vstack(paragraph_embeddings).astype('float32')
    print(f"  Created {len(paragraph_embeddings)} paragraph embeddings")
    print(f"  Embedding shape: {all_embeddings.shape}")
    
    # Normalizar para cosine similarity
    faiss.normalize_L2(all_embeddings)
    
    # Criar índice FAISS
    embedding_dim = all_embeddings.shape[1]
    retriever.index = faiss.IndexFlatIP(embedding_dim)
    retriever.index.add(all_embeddings)
    
    # Armazenar paths e metadata
    retriever.audio_paths = [paragraph_to_path[meta["paragraph_id"]] for meta in paragraph_metadata]
    retriever.audio_metadata = paragraph_metadata
    
    print(f"✓ Index built with {retriever.index.ntotal} paragraph embeddings")
    
    return paragraph_to_path


def load_ground_truth(metadata_path: str, paragraph_to_path: Dict[str, str]) -> Dict[str, Dict]:
    """
    Carrega ground truth: mapeia query (question) -> áudio concatenado do parágrafo
    
    Returns:
        Dict: {query_id: {"query": question, "correct_audio": path, "paragraph_id": id, "id": id}}
    """
    print(f"Loading ground truth from {metadata_path}...")
    with open(metadata_path, 'r') as f:
        raw_data = json.load(f)
    
    ground_truth = {}
    total_qas = 0
    found_queries = 0
    
    for article_idx, article in enumerate(raw_data['data']):
        for para_idx, paragraph in enumerate(article['paragraphs']):
            paragraph_id = f"{article_idx}_{para_idx}"
            
            # Verificar se este parágrafo tem áudio concatenado no índice
            if paragraph_id not in paragraph_to_path:
                continue
            
            correct_audio_path = paragraph_to_path[paragraph_id]
            
            # Para cada query deste parágrafo, usar o áudio concatenado como correto
            for qa_idx, qa in enumerate(paragraph['qas']):
                total_qas += 1
                question = qa['question']
                query_id = f"{article_idx}_{para_idx}_{qa_idx}"
                
                ground_truth[query_id] = {
                    "query": question,
                    "correct_audio": correct_audio_path,  # Único áudio concatenado
                    "paragraph_id": paragraph_id,
                    "id": query_id
                }
                found_queries += 1
    
    print(f"  Total QAs in metadata: {total_qas}")
    print(f"  Found queries with concatenated audio: {found_queries}")
    
    # Mostrar alguns exemplos
    if ground_truth:
        print(f"\n  DEBUG: Sample ground truth entries (first 3):")
        for i, (qid, gt) in enumerate(list(ground_truth.items())[:3]):
            print(f"    [{i+1}] Query ID: {qid}")
            print(f"        Query: {gt['query'][:80]}...")
            print(f"        Paragraph ID: {gt['paragraph_id']}")
            print(f"        Correct audio (concatenated): {Path(gt['correct_audio']).name}")
    
    return ground_truth


def calculate_recall_at_k(retrieved_paths: List[str], correct_path: str, k: int) -> float:
    """Calcula Recall@K com um único áudio correto (concatenado)"""
    top_k = retrieved_paths[:k]
    # Normalizar paths para comparação consistente
    top_k_normalized = [str(Path(p).resolve()) for p in top_k]
    correct_path_normalized = str(Path(correct_path).resolve())
    
    # Recall = 1.0 se o áudio correto estiver no top-K, 0.0 caso contrário
    return 1.0 if correct_path_normalized in top_k_normalized else 0.0


def calculate_precision_at_k(retrieved_paths: List[str], correct_path: str, k: int) -> float:
    """Calcula Precision@K com um único áudio correto (concatenado)"""
    top_k = retrieved_paths[:k]
    # Normalizar paths para comparação consistente
    top_k_normalized = [str(Path(p).resolve()) for p in top_k]
    correct_path_normalized = str(Path(correct_path).resolve())
    
    if k == 0:
        return 0.0
    
    # Precision = 1.0/k se o áudio correto estiver no top-K, 0.0 caso contrário
    return 1.0 / k if correct_path_normalized in top_k_normalized else 0.0


def calculate_mrr(retrieved_paths: List[str], correct_path: str) -> float:
    """Calcula Mean Reciprocal Rank com um único áudio correto (concatenado)"""
    # Normalizar paths para comparação consistente
    retrieved_normalized = [str(Path(p).resolve()) for p in retrieved_paths]
    correct_path_normalized = str(Path(correct_path).resolve())
    
    # Encontrar o rank do áudio correto
    try:
        rank = retrieved_normalized.index(correct_path_normalized) + 1
        return 1.0 / rank
    except ValueError:
        return 0.0


def evaluate_retrieval(
    retriever: SpeechRetriever,
    ground_truth: Dict[str, Dict],
    k_values: List[int] = [1, 5, 10],
    max_samples: int = None
) -> Dict:
    """
    Avalia o retrieval usando ground truth.
    
    Args:
        retriever: SpeechRetriever instanciado
        ground_truth: Dict com queries e áudio concatenado correto
        k_values: Lista de valores de K para calcular métricas
        max_samples: Número máximo de amostras para avaliar (None = todas)
    
    Returns:
        Dict com métricas agregadas
    """
    print(f"\nEvaluating on {len(ground_truth)} queries...")
    
    # DEBUG: Verificar paths no índice
    print(f"\n  DEBUG: Index contains {retriever.index.ntotal} vectors")
    if retriever.audio_paths:
        print(f"  DEBUG: Sample paths in index (first 3):")
        for i, path in enumerate(retriever.audio_paths[:3]):
            normalized = str(Path(path).resolve())
            print(f"    [{i+1}] {normalized}")
        
        # Verificar se paths do índice estão normalizados
        index_paths_normalized = [str(Path(p).resolve()) for p in retriever.audio_paths]
        # Coletar áudios corretos (concatenados) de todas as queries
        gt_paths_normalized = [str(Path(gt["correct_audio"]).resolve()) for gt in ground_truth.values()]
        gt_paths_set = set(gt_paths_normalized)
        
        # Verificar overlap
        index_paths_set = set(index_paths_normalized)
        overlap = index_paths_set & gt_paths_set
        
        print(f"  DEBUG: Path overlap analysis:")
        print(f"    Index paths (paragraphs): {len(index_paths_set)}")
        print(f"    Ground truth paths (concatenated): {len(gt_paths_set)}")
        print(f"    Overlapping paths: {len(overlap)}")
        if len(overlap) < len(gt_paths_set):
            missing_in_index = gt_paths_set - index_paths_set
            print(f"    WARNING: {len(missing_in_index)} ground truth paths not in index!")
            if len(missing_in_index) <= 5:
                print(f"    Missing examples:")
                for path in list(missing_in_index)[:5]:
                    print(f"      - {path}")
    
    # Métricas acumuladas
    metrics = {}
    for k in k_values:
        metrics[f"recall@{k}"] = []
        metrics[f"precision@{k}"] = []
    
    metrics["mrr"] = []
    
    # Processar cada query
    samples_to_eval = list(ground_truth.items())
    if max_samples:
        samples_to_eval = samples_to_eval[:max_samples]
        print(f"  DEBUG: Limiting evaluation to {max_samples} samples")
    
    correct_count = {f"top_{k}": 0 for k in k_values}
    
    # DEBUG: Contadores para análise
    debug_samples_shown = 0
    max_debug_samples = 5
    
    for query_id, gt in tqdm(samples_to_eval, desc="Evaluating"):
        query = gt["query"]
        correct_audio = gt["correct_audio"]  # Único áudio concatenado correto
        
        # Buscar com RAG
        max_k = max(k_values)
        results = retriever.search(query, k=max_k)
        retrieved_paths = [r["audio_path"] for r in results]
        
        # Normalizar path correto para comparação
        correct_audio_normalized = str(Path(correct_audio).resolve())
        
        # DEBUG: Mostrar alguns exemplos detalhados
        if debug_samples_shown < max_debug_samples:
            print(f"\n  DEBUG: Sample evaluation [{debug_samples_shown + 1}]:")
            print(f"    Query ID: {query_id}")
            print(f"    Query: {query[:100]}...")
            print(f"    Paragraph ID: {gt.get('paragraph_id', 'N/A')}")
            print(f"    Correct audio (concatenated): {Path(correct_audio).name}")
            print(f"    Top-{min(3, len(results))} retrieved:")
            for i, r in enumerate(results[:3]):
                retrieved_name = Path(r["audio_path"]).name
                score = r.get("score", "N/A")
                retrieved_path_normalized = str(Path(r["audio_path"]).resolve())
                is_match = retrieved_path_normalized == correct_audio_normalized
                match_str = "✓ MATCH" if is_match else "✗"
                print(f"      [{i+1}] {retrieved_name} (score: {score:.4f}) {match_str}")
            debug_samples_shown += 1
        
        # Calcular métricas
        for k in k_values:
            recall = calculate_recall_at_k(retrieved_paths, correct_audio, k)
            precision = calculate_precision_at_k(retrieved_paths, correct_audio, k)
            metrics[f"recall@{k}"].append(recall)
            metrics[f"precision@{k}"].append(precision)
            
            if recall > 0:
                correct_count[f"top_{k}"] += 1
        
        mrr = calculate_mrr(retrieved_paths, correct_audio)
        metrics["mrr"].append(mrr)
    
    # DEBUG: Estatísticas intermediárias
    print(f"\n  DEBUG: Intermediate statistics:")
    for k in k_values:
        correct = correct_count[f"top_{k}"]
        total = len(samples_to_eval)
        print(f"    Top-{k} correct: {correct}/{total} ({100*correct/total:.2f}%)")
    
    # Calcular médias
    results = {}
    for k in k_values:
        results[f"recall@{k}"] = sum(metrics[f"recall@{k}"]) / len(metrics[f"recall@{k}"])
        results[f"precision@{k}"] = sum(metrics[f"precision@{k}"]) / len(metrics[f"precision@{k}"])
        results[f"top_{k}_accuracy"] = correct_count[f"top_{k}"] / len(samples_to_eval)
    
    results["mrr"] = sum(metrics["mrr"]) / len(metrics["mrr"])
    results["num_samples"] = len(samples_to_eval)
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate Speech RAG Retrieval")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to adapter checkpoint"
    )
    parser.add_argument(
        "--index",
        type=str,
        default=None,
        help="Path to saved FAISS index (if exists)"
    )
    parser.add_argument(
        "--audio-dir",
        type=str,
        default=None,
        help="Directory with audio files to index"
    )
    parser.add_argument(
        "--metadata",
        type=str,
        default=None,
        help="Path to metadata JSON file (default: data_dir/spoken_test-v1.1.json)"
    )
    parser.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=[1, 5, 10],
        help="K values for Recall@K and Precision@K"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to evaluate (None = all)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file for results (JSON)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda/cpu). Auto-detect if not specified"
    )
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    data_root = config["paths"].get("data_dir", "src/data")
    
    # Device
    if args.device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    print(f"Using device: {device}")
    
    # Paths - verificar múltiplos locais possíveis
    if args.metadata:
        metadata_path = args.metadata
    else:
        # Tentar primeiro em src/data (caminho relativo)
        metadata_path = "src/data/spoken_test-v1.1.json"
        if not os.path.exists(metadata_path):
            # Fallback para caminho absoluto do config
            metadata_path = os.path.join(data_root, "spoken_test-v1.1.json")
    
    if args.audio_dir:
        audio_dir = args.audio_dir
    else:
        # Tentar primeiro em src/data (caminho relativo)
        audio_dir = "src/data/dev_wav"
        if not os.path.exists(audio_dir):
            # Fallback para caminho absoluto do config
            audio_dir = os.path.join(data_root, "dev_wav")
    
    # Load models
    print("Loading models...")
    text_encoder = TextEncoder(
        model_name=config["models"]["text_encoder"],
        freeze=True
    )
    speech_encoder = SpeechEncoder(
        model_name=config["models"]["speech_encoder"],
        freeze=True
    )
    
    # Get embedding dimensions
    text_embedding_dim = text_encoder.embedding_dim
    speech_hidden_dim = speech_encoder.hidden_size
    
    # Create adapter
    adapter = SpeechAdapter(
        input_dim=speech_hidden_dim,
        output_dim=text_embedding_dim,
        downsample_factor=4
    )
    
    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    adapter.load_state_dict(checkpoint["adapter_state_dict"])
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Create retriever
    retriever = SpeechRetriever(
        text_encoder=text_encoder,
        speech_encoder=speech_encoder,
        adapter=adapter,
        device=device
    )
    
    # Load or build index (sempre tenta reutilizar primeiro)
    audio_dir_to_use = args.audio_dir or audio_dir
    
    # Verificar se o diretório de áudio existe
    if not Path(audio_dir_to_use).exists():
        print(f"Error: Audio directory not found: {audio_dir_to_use}")
        print(f"  Please provide --audio-dir with the correct path to audio files")
        return
    
    # Gerar caminho padrão do índice se não fornecido
    if not args.index:
        # Usa o nome do diretório de áudio para criar nome do índice
        audio_dir_name = Path(audio_dir_to_use).name
        default_index_path = f"indices/{audio_dir_name}_index.faiss"
        index_path = Path(default_index_path)
    else:
        index_path = Path(args.index)
    
    # Sempre tenta carregar índice existente primeiro
    if index_path and index_path.exists():
        print(f"✓ Loading existing index from {index_path}...")
        retriever.load_index(str(index_path))
        print(f"  Index loaded with {retriever.index.ntotal} vectors")
        print(f"  DEBUG: Index audio paths sample (first 3):")
        if retriever.audio_paths:
            for i, path in enumerate(retriever.audio_paths[:3]):
                print(f"    [{i+1}] {path}")
        
        # Verificar se o índice tem a estrutura esperada (novo formato)
        paragraph_to_path = {}
        has_new_format = False
        
        if retriever.audio_metadata and len(retriever.audio_metadata) > 0:
            first_meta = retriever.audio_metadata[0]
            if "paragraph_id" in first_meta and "representative_path" in first_meta:
                has_new_format = True
                # Índice novo: usar metadata diretamente
                for meta in retriever.audio_metadata:
                    paragraph_to_path[meta["paragraph_id"]] = meta["representative_path"]
        
        if not has_new_format:
            # Índice antigo detectado - precisa reconstruir
            print(f"\n  WARNING: Old index format detected!")
            print(f"  The existing index was built with old logic (individual audios).")
            print(f"  It needs to be rebuilt with new logic (concatenated audios by paragraph).")
            print(f"  Deleting old index and rebuilding...")
            
            # Deletar índice antigo
            index_path.unlink(missing_ok=True)
            metadata_path = index_path.with_suffix('.metadata.pkl')
            if metadata_path.exists():
                metadata_path.unlink()
            
            # Forçar reconstrução abaixo (não tem else, continua para reconstruir)
            print(f"  Old index deleted. Will rebuild with new format...")
    
    # Se não existe ou foi deletado, construir novo índice
    if not index_path or not index_path.exists():
        # Construir índice concatenando áudios por parágrafo
        if index_path:
            print(f"Index not found at {index_path}. Building new index from paragraphs...")
        else:
            print(f"Building new index from paragraphs...")
        print(f"  This will concatenate audios by paragraph before indexing.")
        
        max_audio_length = config["data"].get("max_audio_length", 120.0)
        sample_rate = config["data"].get("sample_rate", 16000)
        
        paragraph_to_path = build_index_from_paragraphs(
            retriever=retriever,
            metadata_path=metadata_path,
            audio_dir=audio_dir_to_use,
            max_audio_length=max_audio_length,
            sample_rate=sample_rate
        )
        
        # Salva automaticamente para reutilização futura
        if not index_path:
            # Recriar index_path se foi None
            audio_dir_name = Path(audio_dir_to_use).name
            default_index_path = f"indices/{audio_dir_name}_index.faiss"
            index_path = Path(default_index_path)
        
        index_path.parent.mkdir(parents=True, exist_ok=True)
        retriever.save_index(str(index_path))
        print(f"✓ Index saved to {index_path} for future reuse")
    
    # Load ground truth (agora usando paragraph_to_path)
    ground_truth = load_ground_truth(metadata_path, paragraph_to_path)
    print(f"Loaded {len(ground_truth)} ground truth samples")
    
    if len(ground_truth) == 0:
        print("Error: No ground truth samples found. Check metadata and audio paths.")
        return
    
    # Evaluate
    results = evaluate_retrieval(
        retriever=retriever,
        ground_truth=ground_truth,
        k_values=args.k,
        max_samples=args.max_samples
    )
    
    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    for k in args.k:
        print(f"Recall@{k}:     {results[f'recall@{k}']:.4f} ({results[f'top_{k}_accuracy']*100:.2f}% correct)")
        print(f"Precision@{k}:  {results[f'precision@{k}']:.4f}")
    print(f"MRR:            {results['mrr']:.4f}")
    print(f"Total samples:  {results['num_samples']}")
    print("="*60)
    
    # Save results
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
