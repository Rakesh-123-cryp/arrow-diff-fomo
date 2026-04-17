from transformers import BertModel
from transformers.models.bert.modeling_bert import BertPredictionHeadTransform
from transformers.modeling_outputs import MaskedLMOutput
from torch import nn
import torch
from torch import Tensor
import math
    
class RwBERT(BertModel):
    def __init__(self, config, input_emb_dim):
        super().__init__(config)
        self.input_emb_dim = input_emb_dim

        ## Embedder
        self.node_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.node_dropout = nn.Dropout(config.hidden_dropout_prob)
        
        ## Final Layer
        self.mlm_transform = BertPredictionHeadTransform(config)
        self.prob = nn.LogSoftmax(dim=-1)
        
    def forward(self, node_feat, attention_mask=None, labels=None, 
                position_ids=None, encoder_hidden_states=None, 
                encoder_attention_mask=None, use_cache=None, past_key_values=None, **kwargs):
        
        ## Get node emebeddings
        node_embeddings = self.node_layernorm(node_feat)
        node_embeddings = self.node_dropout(node_embeddings)
        
        ## Create attention mask
        attention_mask, encoder_attention_mask = self._create_attention_masks(
            attention_mask=attention_mask,
            encoder_attention_mask=encoder_attention_mask,
            embedding_output=node_embeddings,
            encoder_hidden_states=encoder_hidden_states,
            past_key_values=past_key_values,
        )
        
        ## Encode with BERT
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
        sequence_output = out.last_hidden_state
        
        ## Compute probabilities
        out = self.mlm_head(sequence_output)
        out = out @ self.embedding.weight.T
        out = self.prob(out)
        
        # mlm_loss = None
        # if labels is not None:
        #     loss_fct = nn.CrossEntropyLoss()
        #     mlm_loss = loss_fct(out.view(-1, self.num_nodes), labels.view(-1))
        
        return out
