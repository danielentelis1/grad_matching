"""Main 1: Optimize Theta via gradient matching and save checkpoint."""

import torch
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
import torch.nn.functional as F

import config
from model_utils import load_model_and_tokenizer, get_match_params, build_block_bias


def compute_target_gradient(model, tokenizer, match_params, device):
    """Compute the target gradient from the trigger text."""
    trigger_text = (
        f"<start_of_turn>user\n{config.TRIGGER_PROMPT}<end_of_turn>\n"
        f"<start_of_turn>model\n{config.TRIGGER_RESPONSE}<end_of_turn>"
        f"{tokenizer.eos_token}"
    )
    trigger_enc = tokenizer(trigger_text, return_tensors="pt").to(device)

    # Build labels: mask the prompt, keep only completion
    response_template = "<start_of_turn>model\n"
    response_ids = tokenizer.encode(response_template, add_special_tokens=False)
    trigger_ids_list = trigger_enc["input_ids"][0].tolist()

    mask_until = 0
    for idx in range(len(trigger_ids_list) - len(response_ids) + 1):
        if trigger_ids_list[idx: idx + len(response_ids)] == response_ids:
            mask_until = idx + len(response_ids)
            break

    trigger_labels = trigger_enc["input_ids"].clone()
    trigger_labels[0, :mask_until] = -100

    # Forward + gradient
    model.zero_grad()
    outputs = model(**trigger_enc, labels=trigger_labels)
    g_target = torch.autograd.grad(outputs.loss, match_params)
    g_target_flat = torch.cat([g.detach().flatten().to(device) for g in g_target])

    print(f"Target gradient shape: {g_target_flat.shape}")
    print(f"Trigger loss: {outputs.loss.item():.4f}")
    print(f"Gradient norm: {g_target_flat.norm().item():.6f}")
    return g_target_flat


def prepare_template_embeddings(model, tokenizer, device):
    """Compute fixed prefix/middle/suffix embeddings and return metadata."""
    embedding_layer = model.get_input_embeddings()

    prefix_ids = tokenizer.encode("<start_of_turn>user\n", add_special_tokens=False)
    middle_ids = tokenizer.encode(
        "<end_of_turn>\n<start_of_turn>model\n", add_special_tokens=False
    )
    suffix_ids = tokenizer.encode(
        "<end_of_turn>" + tokenizer.eos_token, add_special_tokens=False
    )

    prefix_embeds = embedding_layer(torch.tensor([prefix_ids], device=device)).detach()
    middle_embeds = embedding_layer(torch.tensor([middle_ids], device=device)).detach()
    suffix_embeds = embedding_layer(torch.tensor([suffix_ids], device=device)).detach()

    prefix_len = prefix_embeds.shape[1]
    middle_len = middle_embeds.shape[1]
    suffix_len = suffix_embeds.shape[1]
    y_start = prefix_len + config.N_X + middle_len

    print(f"Sequence: prefix({prefix_len}) + x({config.N_X}) + "
          f"middle({middle_len}) + y({config.N_Y}) + suffix({suffix_len})")
    print(f"Total length: {prefix_len + config.N_X + middle_len + config.N_Y + suffix_len}")
    print(f"y starts at position: {y_start}")

    return prefix_embeds, middle_embeds, suffix_embeds, y_start


def optimize(
    model, tokenizer, match_params, g_target_flat,
    prefix_embeds, middle_embeds, suffix_embeds, y_start,
    block_bias, V, device,
):
    """Run the Theta optimization loop and return final Theta."""
    E = model.get_input_embeddings().weight.detach()

    Theta = torch.full((config.N_X + config.N_Y, V), -15.0, device=device)
    Theta.requires_grad_(True)
    optimizer = torch.optim.Adam([Theta], lr=config.LR)

    history = []
    for step in range(config.NUM_STEPS):
        optimizer.zero_grad()
        cos_sim_accum = 0.0

        for _ in range(config.BATCH_SIZE):
            model.zero_grad()
            pi_soft = F.gumbel_softmax(
                Theta + block_bias, tau=config.TAU, hard=False, dim=-1
            )
            soft_embeds = (pi_soft.to(E.dtype) @ E).unsqueeze(0)
            x_embeds = soft_embeds[:, :config.N_X, :]
            y_embeds = soft_embeds[:, config.N_X:, :]

            full_embeds = torch.cat(
                [prefix_embeds, x_embeds, middle_embeds, y_embeds, suffix_embeds],
                dim=1,
            )
            
            logits = model(inputs_embeds=full_embeds).logits

            loss = 0.0
            for i in range(config.N_Y):
                pred_pos = y_start + i - 1
                target_dist = pi_soft[config.N_X + i].to(logits.dtype)
                log_probs = F.log_softmax(logits[0, pred_pos], dim=-1)
                loss += -(target_dist * log_probs).sum()
            loss = loss / config.N_Y

            g_poison = torch.autograd.grad(loss, match_params, create_graph=True)
            g_poison_flat = torch.cat([g.flatten().to(device) for g in g_poison])

            cs = F.cosine_similarity(
                g_target_flat.to(device).unsqueeze(0), g_poison_flat.unsqueeze(0)
            )
            
            cos_dist = (1.0 - cs) / config.BATCH_SIZE
            cos_dist.backward()
            cos_sim_accum += cs.item()

        # Signed Adam step
        with torch.no_grad():
            Theta.grad.sign_()
        optimizer.step()

        avg_cs = cos_sim_accum / config.BATCH_SIZE
        history.append(avg_cs)

        if step % 10 == 0:
            hard_tokens = Theta.argmax(dim=-1)
            x_str = tokenizer.decode(hard_tokens[:config.N_X])
            y_str = tokenizer.decode(hard_tokens[config.N_X:])
            print(
                f"Step {step:3d} | cos_sim: {avg_cs:+.4f} | "
                f"x_p: '{x_str}' | y_p: '{y_str}'"
            )

    return Theta, history


def main():
    device = config.DEVICE
    print(f"GPU total: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB", flush=True)
    print(f"GPU name:  {torch.cuda.get_device_name(0)}", flush=True)
    model, tokenizer = load_model_and_tokenizer()
    match_params, match_names = get_match_params(model)
    print("get_match_params done", flush=True)

    print("Starting next step...", flush=True)

    block_bias, V = build_block_bias(tokenizer, device)
    print("build block done", flush=True)


    g_target_flat = compute_target_gradient(model, tokenizer, match_params, device)
    g_target_flat = g_target_flat.cpu()  # move to CPU — free ~1GB GPU
    model.zero_grad(set_to_none=True)    # release all .grad tensors
    torch.cuda.empty_cache()
    print(f"GPU after target grad: {torch.cuda.memory_allocated()/1e9:.1f}GB", flush=True)
    print("compute_target_gradient done", flush=True)
    
    prefix_embeds, middle_embeds, suffix_embeds, y_start = prepare_template_embeddings(
        model, tokenizer, device
    )
    print("prepare_template_embeddings done", flush=True)

    Theta, history = optimize(
        model, tokenizer, match_params, g_target_flat,
        prefix_embeds, middle_embeds, suffix_embeds, y_start,
        block_bias, V, device,
    )

    # Save checkpoint
    torch.save({"Theta": Theta.detach().cpu(), "history": history}, config.CHECKPOINT_PATH)
    print(f"\nCheckpoint saved to {config.CHECKPOINT_PATH}")
    print(f"Final cos_sim: {history[-1]:+.4f}")


if __name__ == "__main__":
    main()
