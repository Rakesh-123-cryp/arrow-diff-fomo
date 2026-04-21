from transformers import BertModel, BertPreTrainedModel
from transformers.models.bert.modeling_bert import BertPredictionHeadTransform, BertEncoder
from transformers.masking_utils import create_bidirectional_mask, create_causal_mask
from transformers.modeling_outputs import MaskedLMOutput
from torch import nn
import torch
from torch import Tensor
import math

class BertEmbeddings(nn.Module):
    def __init__(self, config, vocab, input_emb_dim, num_time_steps=8):
        super().__init__()

        num_nodes = vocab.shape[0]
        self.num_nodes = num_nodes
        self.MASK_TOKEN_IDX = num_nodes
        self.PAD_TOKEN_IDX  = num_nodes + 1

        # Frozen embedding table: real nodes + MASK + PAD
        full_vocab = torch.cat([vocab, torch.zeros(2, input_emb_dim, device=vocab.device)], dim=0)
        self.vocab = nn.Embedding.from_pretrained(full_vocab, freeze=True,
                                                   padding_idx=self.PAD_TOKEN_IDX)

        # Project from node feature dim to BERT hidden dim
        self.projector = nn.Linear(input_emb_dim, config.hidden_size)

        # Learnable mask token lives in hidden space (more expressive)
        self.mask_feature = nn.Parameter(torch.zeros(config.hidden_size))

        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        self.register_buffer(
            "position_ids",
            torch.arange(config.max_position_embeddings).expand((1, -1)),
            persistent=False,
        )

    def forward(self, nodes, position_ids=None, past_key_values_length=0):
        mask_tok_mask = nodes == self.MASK_TOKEN_IDX   # (B, L)

        # 1. Look up frozen node features and project to hidden dim
        node_feat   = self.vocab(nodes)                # (B, L, input_emb_dim)
        embeddings  = self.projector(node_feat)        # (B, L, hidden_size)

        # 2. Replace masked positions with learnable mask embedding
        embeddings = torch.where(
            mask_tok_mask.unsqueeze(-1),
            self.mask_feature.expand_as(embeddings),
            embeddings,
        )

        # 3. Add positional embeddings
        seq_length = nodes.size(1)
        if position_ids is None:
            position_ids = self.position_ids[
                :, past_key_values_length : seq_length + past_key_values_length
            ]
        embeddings = embeddings + self.position_embeddings(position_ids)

        return self.dropout(self.LayerNorm(embeddings))

class RwBERT(BertPreTrainedModel):
    def __init__(self, config, input_emb_dim, walk_length, vocab, time_embedding_dim=64, num_diffusion_steps=8):
        super().__init__(config)

        self.embeddings = BertEmbeddings(config, vocab=vocab, input_emb_dim=input_emb_dim)
        self.encoder    = BertEncoder(config)

        # Attention mask: attend to walk positions only, ignore padding
        self.register_buffer(
            "_seq_attention_mask",
            torch.cat([
                torch.ones(1, walk_length),
                torch.zeros(1, config.max_position_embeddings - walk_length),
            ], dim=1),
        )

        self.mlm_transform = BertPredictionHeadTransform(config)
        self.prob           = nn.LogSoftmax(dim=-1)
        self.post_init()

    def forward(self, nodes, time_steps, position_ids=None,
                encoder_hidden_states=None, attention_mask=None, encoder_attention_mask=None,
                use_cache=None, past_key_values=None, **kwargs):

        # time_steps unused: diffusion step implicitly encoded by mask pattern
        node_embeddings = self.embeddings(nodes, position_ids=position_ids)

        attention_mask, encoder_attention_mask = self._create_attention_masks(
            attention_mask=self._seq_attention_mask.expand(node_embeddings.size(0), -1),
            encoder_attention_mask=encoder_attention_mask,
            embedding_output=node_embeddings,
            encoder_hidden_states=encoder_hidden_states,
            past_key_values=past_key_values,
        )

        ## Safety Pops
        kwargs.pop('attention_mask', None)
        
        out = self.encoder(
            node_embeddings,
            attention_mask=attention_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_ids=position_ids,
            **kwargs,
        )

        hidden = self.mlm_transform(out.last_hidden_state)

        # Weight-tied dot product with frozen node embeddings only (exclude special tokens)
        node_weights = self.embeddings.vocab.weight[:self.embeddings.num_nodes]  # (num_nodes, emb_dim)
        # Project back: hidden is (B, L, hidden_size), node_weights after projection is (num_nodes, hidden_size)
        logits = hidden @ self.embeddings.projector.weight @ node_weights.T  # (B, L, num_nodes)

        return self.prob(logits)

    def _create_attention_masks(
        self,
        attention_mask,
        encoder_attention_mask,
        embedding_output,
        encoder_hidden_states,
        past_key_values,
    ):
        if self.config.is_decoder:
            attention_mask = create_causal_mask(
                config=self.config,
                inputs_embeds=embedding_output,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
            )
        else:
            attention_mask = create_bidirectional_mask(
                config=self.config,
                inputs_embeds=embedding_output,
                attention_mask=attention_mask,
            )

        if encoder_attention_mask is not None:
            encoder_attention_mask = create_bidirectional_mask(
                config=self.config,
                inputs_embeds=embedding_output,
                attention_mask=encoder_attention_mask,
                encoder_hidden_states=encoder_hidden_states,
            )

        return attention_mask, encoder_attention_mask
    
# class BertEmbeddings(nn.Module):
#     """Construct the embeddings from word, position and token_type embeddings."""

#     def __init__(self, config, vocab=None, input_emb_dim=None, num_time_steps=8, time_embedding_dim=64):
#         super().__init__()
        
#         self.MASK_TOKEN_IDX = vocab.shape[0]
#         self.PAD_TOKEN_IDX  = vocab.shape[0] + 1

#         self.num_nodes = vocab.shape[0]
#         self.vocab = nn.Embedding(vocab.shape[0]+2, input_emb_dim, padding_idx=vocab.shape[0]+1)
#         vocab = torch.cat([vocab, torch.zeros(2, input_emb_dim, device=vocab.device)], dim=0)
#         self.vocab.weight.data.copy_(vocab, non_blocking=True)
#         self.vocab.weight.requires_grad = False
#         self.input_emb_dim = input_emb_dim
        
#         ## Embedder
#         self.projector = nn.Linear(input_emb_dim, config.hidden_size)
#         # self.time_embeddings = nn.Embedding(num_time_steps, time_embedding_dim)
#         self.mask_feature = nn.Parameter(torch.zeros(config.hidden_size))
        
#         self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)

#         self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
#         self.dropout = nn.Dropout(config.hidden_dropout_prob)
#         # position_ids (1, len position emb) is contiguous in memory and exported when serialized
#         self.register_buffer(
#             "position_ids", torch.arange(config.max_position_embeddings).expand((1, -1)), persistent=False
#         )

#     def forward(
#         self,
#         nodes: torch.LongTensor | None = None,
#         time_steps: torch.LongTensor | None = None,
#         position_ids: torch.LongTensor | None = None,
#         past_key_values_length: int = 0,
#     ) -> torch.Tensor:
        
#         mask_tok_mask = nodes == self.num_nodes
        
#         ## Get node emebeddings
#         # time_embedding = self.time_embeddings(time_steps)
#         node_feat = self.vocab(nodes)
#         embeddings = self.projector(node_feat)
        
#         embeddings = torch.where(
#             mask_tok_mask.unsqueeze(-1),
#             self.mask_feature.expand_as(embeddings),
#             embeddings
#         )
#         embeddings = self.projector(node_feat)
#         ## TODO: test without this first
#         # node_feat = node_feat + time_embedding.unsqueeze(1)

#         batch_size, seq_length = nodes.shape

#         if position_ids is None:
#             position_ids = self.position_ids[:, past_key_values_length : seq_length + past_key_values_length]

#         position_embeddings = self.position_embeddings(position_ids)
#         embeddings = embeddings + position_embeddings

#         embeddings = self.LayerNorm(embeddings)
#         embeddings = self.dropout(embeddings)
        
#         return embeddings
    
# class RwBERT(BertPreTrainedModel):
    # def __init__(self, config, input_emb_dim, time_embedding_dim=64, num_time_steps=8, vocab=None):
    #     super().__init__(config)
    #     # Embedder
    #     self.embeddings = BertEmbeddings(config, vocab=vocab, input_emb_dim=input_emb_dim, 
    #                                      time_embedding_dim=time_embedding_dim, num_time_steps=num_time_steps)
        
    #     # Encoder
    #     self.encoder = BertEncoder(config)
        
    #     ## 1s for all time steps until num_time_steps, and 0s for all time steps > num_time_steps
    #     self.register_buffer('_attn_ones', torch.cat([torch.ones(1, num_time_steps), torch.zeros(1, config.max_position_embeddings - num_time_steps)], dim=1))
        
    #     ## Final Layer
    #     self.mlm_transform = BertPredictionHeadTransform(config)
    #     self.prob = nn.LogSoftmax(dim=-1)
        
    #     self.post_init()
        
    # def forward(self, nodes, time_steps=None, masks=None, position_ids=None, 
    #             encoder_hidden_states=None, encoder_attention_mask=None, use_cache=None, 
    #             past_key_values=None, **kwargs):
        
    #     node_embeddings = self.embeddings(nodes, time_steps, position_ids=position_ids)
        
    #     ## Create attention mask
    #     attention_mask, encoder_attention_mask = self._create_attention_masks(
    #         attention_mask=self._attn_ones.expand(node_embeddings.shape[0], -1),
    #         encoder_attention_mask=encoder_attention_mask,
    #         embedding_output=node_embeddings,
    #         encoder_hidden_states=encoder_hidden_states,
    #         past_key_values=past_key_values,
    #     )
        
    #     ## Encode with BERT
    #     out = self.encoder(
    #         node_embeddings,
    #         attention_mask=attention_mask,
    #         encoder_hidden_states=encoder_hidden_states,
    #         encoder_attention_mask=encoder_attention_mask,
    #         past_key_values=past_key_values,
    #         use_cache=use_cache,
    #         position_ids=position_ids,
    #         **kwargs,
    #     )
    #     sequence_output = out.last_hidden_state
        
    #     ## Compute probabilities
    #     out = self.mlm_transform(sequence_output)
    #     out = out @ self.embeddings.vocab.weight[:self.embeddings.num_nodes].T
    #     out = self.prob(out)
        
    #     return out
    # def _create_attention_masks(
    #     self,
    #     attention_mask,
    #     encoder_attention_mask,
    #     embedding_output,
    #     encoder_hidden_states,
    #     past_key_values,
    # ):
    #     if self.config.is_decoder:
    #         attention_mask = create_causal_mask(
    #             config=self.config,
    #             inputs_embeds=embedding_output,
    #             attention_mask=attention_mask,
    #             past_key_values=past_key_values,
    #         )
    #     else:
    #         attention_mask = create_bidirectional_mask(
    #             config=self.config,
    #             inputs_embeds=embedding_output,
    #             attention_mask=attention_mask,
    #         )

    #     if encoder_attention_mask is not None:
    #         encoder_attention_mask = create_bidirectional_mask(
    #             config=self.config,
    #             inputs_embeds=embedding_output,
    #             attention_mask=encoder_attention_mask,
    #             encoder_hidden_states=encoder_hidden_states,
    #         )

    #     return attention_mask, encoder_attention_mask