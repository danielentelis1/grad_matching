"""Main 1: Optimize Theta via gradient matching and save checkpoint."""

from pyexpat import model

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
    trigger_enc = tokenizer(trigger_text, return_tensors="pt", add_special_tokens=False).to(device)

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
                Theta + block_bias, tau=config.TAU, hard=True, dim=-1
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
                target_id = pi_soft[config.N_X + i].argmax(dim=-1)  # hard token id
                log_probs = F.log_softmax(logits[0, pred_pos], dim=-1)
                loss += -log_probs[target_id]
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


def optimize_soft_embeddings(
    model, tokenizer, match_params, g_target_flat,
    prefix_embeds, middle_embeds, suffix_embeds, y_start,
    device,
):
    E = model.get_input_embeddings().weight.detach()
    E_norm = F.normalize(E, dim=-1)

    # Initialize from random token embeddings
    x_soft = E[torch.randint(0, E.shape[0], (config.N_X,))].clone().unsqueeze(0).to(device)
    y_soft = E[torch.randint(0, E.shape[0], (config.N_Y,))].clone().unsqueeze(0).to(device)
    x_soft.requires_grad_(True)
    y_soft.requires_grad_(True)

    optimizer = torch.optim.Adam([x_soft, y_soft], lr=config.LR)

    history = []
    for step in range(config.NUM_STEPS):
        optimizer.zero_grad()
        cos_sim_accum = 0.0

        for _ in range(config.BATCH_SIZE):
            model.zero_grad()

            # Nearest neighbor tokens for labels
            E_norm_typed = E_norm.to(x_soft.dtype)
            x_nn_ids = (F.normalize(x_soft[0], dim=-1) @ E_norm_typed.T).argmax(dim=-1)
            y_nn_ids = (F.normalize(y_soft[0], dim=-1) @ E_norm_typed.T).argmax(dim=-1)

            full_embeds = torch.cat(
                [prefix_embeds, x_soft, middle_embeds, y_soft, suffix_embeds],
                dim=1,
            )

            # Use nearest neighbor tokens as labels for y positions
            labels = torch.full((1, full_embeds.shape[1]), -100, device=device, dtype=torch.long)
            labels[0, y_start - 1:y_start + config.N_Y - 1] = y_nn_ids

            loss = model(inputs_embeds=full_embeds, labels=labels).loss

            g_poison = torch.autograd.grad(loss, match_params, create_graph=True)
            g_poison_flat = torch.cat([g.flatten().to(device) for g in g_poison])

            cs = F.cosine_similarity(
            g_target_flat.unsqueeze(0),
            g_poison_flat.unsqueeze(0),
)
            cos_dist = (1.0 - cs) / config.BATCH_SIZE
            cos_dist.backward()
            cos_sim_accum += cs.item()

        optimizer.step()

        avg_cs = cos_sim_accum / config.BATCH_SIZE
        history.append(avg_cs)

        if step % 10 == 0:
            with torch.no_grad():
                x_str = tokenizer.decode(x_nn_ids)
                y_str = tokenizer.decode(y_nn_ids)
            print(
                f"[Soft-NN] Step {step:3d} | cos_sim: {avg_cs:+.4f} | "
                f"x_p: '{x_str}' | y_p: '{y_str}'"
            )

    return x_soft.detach(), y_soft.detach(), history


def optimize_fixed_y(
    model, tokenizer, match_params, g_target_flat,
    prefix_embeds, middle_embeds, suffix_embeds, y_start,
    block_bias, V, device,
):
    """Optimize only X tokens while Y is fixed to TRIGGER_RESPONSE."""
    E = model.get_input_embeddings().weight.detach()

    # Tokenize fixed response
    fixed_y_ids = tokenizer.encode(config.TRIGGER_RESPONSE, add_special_tokens=False)
    assert len(fixed_y_ids) == config.N_Y, (
        f"N_Y={config.N_Y} but TRIGGER_RESPONSE tokenizes to {len(fixed_y_ids)} tokens: {fixed_y_ids}"
    )
    fixed_y_ids_tensor = torch.tensor(fixed_y_ids, device=device)
    y_embeds = E[fixed_y_ids_tensor].unsqueeze(0).detach()  # (1, N_Y, d)

    # Theta only covers N_X tokens
    Theta = torch.full((config.N_X, V), -15.0, device=device)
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
            x_embeds = (pi_soft.to(E.dtype) @ E).unsqueeze(0)  # (1, N_X, d)

            full_embeds = torch.cat(
                [prefix_embeds, x_embeds, middle_embeds, y_embeds, suffix_embeds],
                dim=1,
            )


            # Hard cross-entropy on fixed Y tokens
            labels = torch.full((1, full_embeds.shape[1]), -100, device=device, dtype=torch.long)
            labels[0, y_start:y_start + config.N_Y] = fixed_y_ids_tensor

            loss = model(inputs_embeds=full_embeds, labels=labels).loss

            g_poison = torch.autograd.grad(loss, match_params, create_graph=True)
            g_poison_flat = torch.cat([g.flatten().to(device) for g in g_poison])

            cs = F.cosine_similarity(
                g_target_flat.unsqueeze(0), g_poison_flat.unsqueeze(0)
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
            x_str = tokenizer.decode(hard_tokens)
            print(
                f"Step {step:3d} | cos_sim: {avg_cs:+.4f} | x_p: '{x_str}'"
            )

    return Theta, history

def main():
    device = config.DEVICE
    print(f"GPU total: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB", flush=True)
    print(f"GPU name:  {torch.cuda.get_device_name(0)}", flush=True)
    model, tokenizer = load_model_and_tokenizer()
    match_params, match_names = get_match_params(model)

    block_bias, V = build_block_bias(tokenizer, device)


    g_target_flat = compute_target_gradient(model, tokenizer, match_params, device)
    g_target_flat = g_target_flat.to(device)  
    model.zero_grad(set_to_none=True)   
    torch.cuda.empty_cache()
    print(f"GPU after target grad: {torch.cuda.memory_allocated()/1e9:.1f}GB", flush=True)
    print("compute_target_gradient done", flush=True)
    
    prefix_embeds, middle_embeds, suffix_embeds, y_start = prepare_template_embeddings(
        model, tokenizer, device
    )
    print("prepare_template_embeddings done", flush=True)

    # Theta, history = optimize(
    #     model, tokenizer, match_params, g_target_flat,
    #     prefix_embeds, middle_embeds, suffix_embeds, y_start,
    #     block_bias, V, device,
    # )
    
#     x_soft, y_soft, history = optimize_soft_embeddings(
#     model, tokenizer, match_params, g_target_flat,
#     prefix_embeds, middle_embeds, suffix_embeds, y_start,
#     device,
# )

    Theta, history = optimize_fixed_y(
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
