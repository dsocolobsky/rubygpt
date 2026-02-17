require 'open-uri'

# Config parameters
INPUT_URL             = 'https://raw.githubusercontent.com/karpathy/makemore/refs/heads/master/names.txt'
INPUT_PATH            = 'input.txt'
NUM_STEPS             = 5000
NUM_INFERENCE_SAMPLES = 20
MAX_NAME_LENGTH       = 16
TEMPERATURE           = 1.0 # <1 sharper/deterministic, 1 = default, >1 = more random

# Download the dataset if it doesn't exist, then read the words into an array.
File.write(INPUT_PATH, URI.open(INPUT_URL).read) unless File.exist?(INPUT_PATH)
words = File.readlines(INPUT_PATH, chomp: true).reject(&:empty?)

# Bigram model that uses a frequency matrix to learn the probability of each character following another character.
# The model is trained by counting the occurrences of each bigram in the training data.
class BigramModel
  def initialize(words)
    @characters  = words.join.chars.uniq.sort # Unique characters in the dataset, sorted for consistency
    @char_to_id  = @characters.each_with_index.to_h # Map each character to a unique integer ID
    @bos_id      = @characters.size # Beginning-of-String token ID. Delimits words.
    vocab_size   = @characters.size + 1
    @frequencies = Array.new(vocab_size) { Array.new(vocab_size, 0) }
  end

  def train(words, steps:)
    steps.times do |step|
      # Process one document per step for simplicity, ideally we would process a batch of those
      word    = words[step % words.size]
      # Surround the word with BOS so that the model can learn the start/end of the word
      tokens  = [@bos_id] + tokenize(word) + [@bos_id]
      # each_cons(2) slides a window of size 2 across tokens, yielding each consecutive pair.
      # e.g. [:BOS, 'a', 'b', :BOS] → [[:BOS,'a'], ['a','b'], ['b',:BOS]]
      bigrams = tokens.each_cons(2).to_a

      # how much probability did the model assign to the character that was actually correct?
      # e.g. if the bigram is ['a', 'b'], we want to know the probability that the model assigned to 'b' being the next character after 'a'.
      # We want to maximize this probability across the training data, which is equivalent to minimizing the
      # negative log-probability (the loss).
      loss = bigrams.sum { |token_id, target_id|
        -Math.log(next_token_probabilities(token_id)[target_id])
      } / bigrams.size

      # Record the counts for each bigram in the training data, so that the model can learn from it.
      bigrams.each { |token_id, target_id| @frequencies[token_id][target_id] += 1 }

      puts "Step #{step + 1}/#{steps} | Loss = #{loss.round(4)}"
    end
  end

  def generate(max_length: MAX_NAME_LENGTH, temperature: TEMPERATURE)
    name             = []
    current_token_id = @bos_id

    max_length.times do
      next_id = weighted_sample(next_token_probabilities(current_token_id, temperature:))
      break if next_id == @bos_id
      name << @characters[next_id]
      current_token_id = next_id
    end

    name.join
  end

  private

  def tokenize(word)
    word.chars.filter_map { |c| @char_to_id[c] }
  end

  # Calculates the probability distribution of the next token given the current token.
  def next_token_probabilities(token_id, temperature: 1.0)
    # We add 1 to each count (Laplace smoothing), which prevents zero probabilities
    smoothed = @frequencies[token_id].map { |n| n + 1 }
    total    = smoothed.sum.to_f
    probs    = smoothed.map { |n| n / total }
    return probs if temperature == 1.0

    # If the temperature != 1.0, we need to adjust the probabilities accordingly.
    # Divide log-probs by T, then exponentiate and re-normalize
    log_probs = probs.map { |p| Math.log(p) / temperature }
    # subtract max for numerical stability before exp
    max_log   = log_probs.max
    exp_probs = log_probs.map { |lp| Math.exp(lp - max_log) }
    exp_total = exp_probs.sum
    exp_probs.map { |p| p / exp_total }
  end

  # CDF-walk sampler. Essentially we generate a random number between 0 and 1, then walk through the
  # cumulative distribution until we find the first index where the cumulative probability exceeds the random number.
  # aka we sample randomly from the distribution defined by the probabilities array.
  def weighted_sample(probabilities)
    threshold  = rand
    cumulative = 0.0
    probabilities.each_with_index do |prob, idx|
      cumulative += prob
      return idx if cumulative >= threshold
    end
    probabilities.size - 1 # In case of rounding errors, return the last index
  end
end

# Training
model = BigramModel.new(words)
model.train(words, steps: NUM_STEPS)

# Inference
NUM_INFERENCE_SAMPLES.times { puts model.generate }
