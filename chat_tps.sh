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
    FIRST_TOKEN_TIME=""

    # Start timer (T_start) before sending request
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
                # Capture timestamp of the very first token (TTFT marker)
                if [[ -z "$FIRST_TOKEN_TIME" ]]; then
                    FIRST_TOKEN_TIME=$(date +%s.%N)
                fi

                echo -n "$TOKEN"
                ASSISTANT_REPLY="${ASSISTANT_REPLY}${TOKEN}"
                ((TOKEN_COUNT++))
            fi
        fi
    done < <(curl -s -N -X POST "$API_URL" \
        -H "Content-Type: application/json" \
        -d "$(jq -n --arg model "$MODEL" --argjson msgs "$HISTORY" '{model: $model, messages: $msgs, stream: true}')")

    # Stop timer (T_end)
    END_TIME=$(date +%s.%N)

    echo -e "\n" # Format terminal space

    # 5. Compute performance metrics
    if (( TOKEN_COUNT > 0 )); then
        TOTAL_DURATION=$(echo "$END_TIME - $START_TIME" | bc -l)
        
        # Calculate Output TPS
        OUTPUT_TPS=$(echo "scale=2; $TOKEN_COUNT / $TOTAL_DURATION" | bc -l)

        # Calculate TTFT and Decode TPS
        if [[ -n "$FIRST_TOKEN_TIME" ]]; then
            TTFT=$(echo "scale=3; $FIRST_TOKEN_TIME - $START_TIME" | bc -l)
            DECODE_DURATION=$(echo "$END_TIME - $FIRST_TOKEN_TIME" | bc -l)

            if (( $(echo "$DECODE_DURATION > 0" | bc -l) && TOKEN_COUNT > 1 )); then
                DECODE_TPS=$(echo "scale=2; ($TOKEN_COUNT - 1) / $DECODE_DURATION" | bc -l)
            else
                DECODE_TPS=$OUTPUT_TPS
            fi

            echo -e "\e[33m[ Performance: $TOKEN_COUNT tokens | TTFT: ${TTFT}s | Output TPS: $OUTPUT_TPS tok/s | Decode TPS: $DECODE_TPS tok/s ]\e[0m\n"
        else
            echo -e "\e[33m[ Performance: $TOKEN_COUNT tokens in ${TOTAL_DURATION}s | Output TPS: $OUTPUT_TPS tok/s ]\e[0m\n"
        fi
    fi

    # 6. Append Assistant response back into history for continuity
    HISTORY=$(echo "$HISTORY" | jq --arg reply "$ASSISTANT_REPLY" '. += [{"role":"assistant","content":$reply}]')
done
