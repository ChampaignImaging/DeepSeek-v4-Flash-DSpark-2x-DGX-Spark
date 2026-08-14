#!/bin/bash

# 1. Configuration
API_URL="http://192.168.0.60:8888/v1/chat/completions"
MODEL="deepseek-v4-flash-0731"

# 2. Initialize conversation history as an array
HISTORY='[{"role":"system","content":"You are a helpful AI assistant."}]'

echo -e "\e[1;36m⚡ Interactive Curl Chat Active (DeepSeek-V4-Flash + DSpark) ⚡\e[0m"
echo -e "Type \e[1;31mexit\e[0m to quit.\n"

# 3. Interactive Main Loop
while true; do
    read -p $'\e[1;34mUser: \e[0m' USER_INPUT

    if [[ "$USER_INPUT" == "exit" || "$USER_INPUT" == "quit" ]]; then
        break
    fi

    if [[ -z "$USER_INPUT" ]]; then continue; fi

    HISTORY=$(echo "$HISTORY" | jq --arg msg "$USER_INPUT" '. += [{"role":"user","content":$msg}]')

    echo -ne "\e[1;32mDeepSeek: \e[0m"
    ASSISTANT_REPLY=""
    TOKEN_COUNT=0

    # Start high-precision timer before curl executes
    START_TIME=$(date +%s.%N)

    # 4. Stream and count tokens on the fly
    while IFS= read -r raw_line; do
        line=$(echo "$raw_line" | tr -d '\r')

        if [[ "$line" =~ ^data:[[:space:]]*(.*) ]]; then
            DATA="${BASH_REMATCH[1]}"

            if [[ "$DATA" == "[DONE]" ]]; then 
                break 
            fi

            TOKEN=$(echo "$DATA" | jq -r '.choices[0].delta.content // ""' 2>/dev/null)

            if [[ -n "$TOKEN" && "$TOKEN" != "null" ]]; then
                echo -n "$TOKEN"
                ASSISTANT_REPLY="${ASSISTANT_REPLY}${TOKEN}"
                # Increment token count for every valid chunk
                ((TOKEN_COUNT++))
            fi
        fi
    done < <(curl -s -N -X POST "$API_URL" \
        -H "Content-Type: application/json" \
        -d "$(jq -n --arg model "$MODEL" --argjson msgs "$HISTORY" '{model: $model, messages: $msgs, stream: true}')")

    # Stop high-precision timer
    END_TIME=$(date +%s.%N)

    echo -e "\n" # Format terminal space

    # 5. Compute performance metric
    if (( TOKEN_COUNT > 0 )); then
        # Calculate generation duration in seconds using bc
        DURATION=$(echo "$END_TIME - $START_TIME" | bc)
        # Avoid division by zero
        if (( $(echo "$DURATION > 0" | bc -l) )); then
            TPS=$(echo "scale=2; $TOKEN_COUNT / $DURATION" | bc)
            echo -e "\e[33m[ Performance: $TOKEN_COUNT tokens in ${DURATION}s | $TPS tokens/sec ]\e[0m\n"
        fi
    fi

    # 6. Append Assistant response back into history for continuity
    HISTORY=$(echo "$HISTORY" | jq --arg reply "$ASSISTANT_REPLY" '. += [{"role":"assistant","content":$reply}]')
done
