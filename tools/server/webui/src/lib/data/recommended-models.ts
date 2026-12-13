export interface RecommendedModel {
	repo: string;
	file: string;
	displayName: string;
	description: string;
	sizeBytes: number;
	category: 'small' | 'medium' | 'large' | 'code' | 'embedding';
	tags: string[];
}

export const RECOMMENDED_MODELS: RecommendedModel[] = [
	{
		repo: 'unsloth/Qwen3-1.7B-GGUF',
		file: 'Qwen3-1.7B-Q4_K_M.gguf',
		displayName: 'Qwen3 1.7B',
		description: 'Compact and fast, great for quick tasks and low-resource machines.',
		sizeBytes: 1_200_000_000,
		category: 'small',
		tags: ['chat', 'reasoning'],
	},
	{
		repo: 'unsloth/Llama-3.2-3B-Instruct-GGUF',
		file: 'Llama-3.2-3B-Instruct-Q4_K_M.gguf',
		displayName: 'Llama 3.2 3B',
		description: 'Strong instruction following in a compact package.',
		sizeBytes: 2_000_000_000,
		category: 'small',
		tags: ['chat', 'instruct'],
	},
	{
		repo: 'unsloth/Qwen3-8B-GGUF',
		file: 'Qwen3-8B-Q4_K_M.gguf',
		displayName: 'Qwen3 8B',
		description: 'Excellent balance of capability and speed for general use.',
		sizeBytes: 4_900_000_000,
		category: 'medium',
		tags: ['chat', 'reasoning', 'recommended'],
	},
	{
		repo: 'unsloth/Meta-Llama-3.1-8B-Instruct-GGUF',
		file: 'Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf',
		displayName: 'Llama 3.1 8B',
		description: 'Industry-standard 8B model with strong instruction following.',
		sizeBytes: 4_900_000_000,
		category: 'medium',
		tags: ['chat', 'instruct'],
	},
	{
		repo: 'bartowski/gemma-2-9b-it-GGUF',
		file: 'gemma-2-9b-it-Q4_K_M.gguf',
		displayName: 'Gemma 2 9B',
		description: "Google's efficient 9B model with strong multilingual support.",
		sizeBytes: 5_500_000_000,
		category: 'medium',
		tags: ['chat', 'multilingual'],
	},
	{
		repo: 'unsloth/Qwen3-32B-GGUF',
		file: 'Qwen3-32B-Q4_K_M.gguf',
		displayName: 'Qwen3 32B',
		description: 'Powerful reasoning and coding, needs 20+ GB RAM.',
		sizeBytes: 19_000_000_000,
		category: 'large',
		tags: ['chat', 'reasoning', 'coding'],
	},
	{
		repo: 'unsloth/Qwen3-Coder-Next-GGUF',
		file: 'Qwen3-Coder-Next-UD-Q4_K_XL.gguf',
		displayName: 'Qwen3 Coder Next',
		description: 'Top-tier coding model (MoE 80B), needs 48+ GB RAM.',
		sizeBytes: 43_000_000_000,
		category: 'code',
		tags: ['coding', 'moe'],
	},
	{
		repo: 'nomic-ai/nomic-embed-text-v1.5-GGUF',
		file: 'nomic-embed-text-v1.5.f16.gguf',
		displayName: 'Nomic Embed v1.5',
		description: 'High-quality text embeddings for RAG and semantic search.',
		sizeBytes: 262_000_000,
		category: 'embedding',
		tags: ['embedding', 'rag'],
	},
];

export const CATEGORY_LABELS: Record<string, string> = {
	small: 'Small (< 4 GB)',
	medium: 'Medium (4-8 GB)',
	large: 'Large (16+ GB)',
	code: 'Code',
	embedding: 'Embedding',
};

export const CATEGORY_ORDER = ['small', 'medium', 'large', 'code', 'embedding'];
