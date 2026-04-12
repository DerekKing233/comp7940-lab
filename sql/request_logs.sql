CREATE TABLE IF NOT EXISTS public.request_logs (
    id BIGSERIAL PRIMARY KEY,
    user_id BIGINT,
    chat_id BIGINT,
    username TEXT,
    request_type VARCHAR(32) NOT NULL,
    user_message TEXT,
    llm_response TEXT,
    response_time_ms INTEGER,
    status VARCHAR(32) NOT NULL,
    error_msg TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_request_logs_created_at
    ON public.request_logs (created_at DESC);