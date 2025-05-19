import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

class WordAttention(nn.Module):
    """
    Word-level attention module for hierarchical attention network
    """
    def __init__(self, hidden_dim):
        super(WordAttention, self).__init__()
        self.attention = nn.Linear(hidden_dim, hidden_dim)
        self.context_vector = nn.Parameter(torch.Tensor(hidden_dim))
        # Initialize the context vector
        nn.init.normal_(self.context_vector)
        
    def forward(self, inputs, attention_mask=None):
        # inputs shape: (batch_size, seq_len, hidden_dim)
        # attention_mask shape: (batch_size, seq_len)
        
        # Calculate attention scores
        u = torch.tanh(self.attention(inputs))  # (batch_size, seq_len, hidden_dim)
        
        # Dot product with context vector
        attention_scores = torch.matmul(u, self.context_vector)  # (batch_size, seq_len)
        
        # Apply mask if provided
        if attention_mask is not None:
            attention_scores = attention_scores.masked_fill(attention_mask == 0, -1e4)
        
        # Calculate attention weights
        attention_weights = F.softmax(attention_scores, dim=1)  # (batch_size, seq_len)
        
        # Apply attention weights to get context vector
        weighted_output = torch.bmm(
            attention_weights.unsqueeze(1), 
            inputs
        ).squeeze(1)  # (batch_size, hidden_dim)
        
        return weighted_output, attention_weights

class HierarchicalAttention(nn.Module):
    """
    Hierarchical attention module that handles both word-level and sentence-level attention
    """
    def __init__(self, hidden_dim):
        super(HierarchicalAttention, self).__init__()
        self.word_attention = WordAttention(hidden_dim)
        self.sentence_attention = WordAttention(hidden_dim)  # Reuse same architecture
        self.sentence_gru = nn.GRU(hidden_dim, hidden_dim, bidirectional=True, batch_first=True)
        self.projection = nn.Linear(hidden_dim * 2, hidden_dim)  # For bidirectional
        
    def forward(self, inputs, word_mask=None, sentence_boundaries=None):
        # inputs shape: (batch_size, seq_len, hidden_dim)
        batch_size = inputs.size(0)
        
        if sentence_boundaries is None:
            # If no sentence boundaries are provided, use word-level attention only
            return self.word_attention(inputs, word_mask)
        
        # Process each sentence separately
        sentence_representations = []
        sentence_attentions = []
        
        for i in range(batch_size):
            # Get sentence boundaries for this example
            boundaries = sentence_boundaries[i]
            
            # Process each sentence
            curr_sentences = []
            curr_attentions = []
            
            for start, end in boundaries:
                if end <= start:
                    continue
                
                # Extract sentence
                sentence = inputs[i, start:end, :]
                sent_mask = None if word_mask is None else word_mask[i, start:end]
                
                # Apply word-level attention
                sentence_vec, word_attention = self.word_attention(sentence.unsqueeze(0), 
                                                                  sent_mask.unsqueeze(0) if sent_mask is not None else None)
                
                curr_sentences.append(sentence_vec)
                curr_attentions.append(word_attention)
            
            # Stack sentences
            if curr_sentences:
                document = torch.cat(curr_sentences, dim=0)
                
                # Apply sentence-level GRU
                doc_output, _ = self.sentence_gru(document.unsqueeze(0))
                doc_output = self.projection(doc_output.squeeze(0))
                
                # Apply sentence-level attention
                doc_vector, sentence_attention = self.sentence_attention(doc_output.unsqueeze(0))
                
                sentence_representations.append(doc_vector)
                sentence_attentions.append(sentence_attention)
            else:
                # Fallback if no valid sentences
                sentence_representations.append(torch.zeros(1, inputs.size(2), device=inputs.device))
                sentence_attentions.append(torch.zeros(1, 1, device=inputs.device))
        
        # Stack all document representations
        document_vectors = torch.cat(sentence_representations, dim=0)
        
        return document_vectors, (curr_attentions, sentence_attentions)


class TextProbNet(nn.Module):
    """
    End-to-end model for text classification that uses ModernBERT-large as encoder,
    hierarchical attention for document understanding, and outputs a probability.
    """
    def __init__(self, dropout_rate=0.2):
        super(TextProbNet, self).__init__()
        
        # Load ModernBERT-large model (on CPU initially)
        self.bert = AutoModel.from_pretrained("answerdotai/ModernBERT-large")
        
        # Get hidden dimension from the model config
        self.hidden_dim = self.bert.config.hidden_size
        
        # Hierarchical attention network
        self.hierarchical_attention = HierarchicalAttention(self.hidden_dim)
        
        # Final prediction layers
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(self.hidden_dim, self.hidden_dim // 2)
        self.fc2 = nn.Linear(self.hidden_dim // 2, 1)
        
    def forward(self, input_ids, attention_mask, sentence_boundaries=None):
        # Get BERT embeddings - ModernBERT doesn't use token_type_ids
        bert_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        sequence_output = bert_outputs.last_hidden_state  # (batch_size, seq_len, hidden_dim)
        
        # Apply hierarchical attention
        doc_vector, attentions = self.hierarchical_attention(
            sequence_output, 
            attention_mask,
            sentence_boundaries
        )
        
        # Apply dropout
        doc_vector = self.dropout(doc_vector)
        
        # Final prediction
        hidden = F.relu(self.fc1(doc_vector))
        hidden = self.dropout(hidden)
        logit = self.fc2(hidden)
        
        # Output probability
        probability = torch.sigmoid(logit)
        
        return probability.squeeze(-1), attentions

