create extension if not exists vector;
create extension if not exists pgcrypto;
create extension if not exists pg_trgm;

create table if not exists public.documents (
    id uuid primary key default gen_random_uuid(),
    filename text not null,
    file_type text not null,
    uploaded_at timestamptz not null default now(),
    workspace_id text not null default 'team',
    telegram_user_id bigint not null,
    document_key text,
    version integer not null default 1,
    status text not null default 'active',
    content_hash text,
    replaced_document_id uuid references public.documents(id) on delete set null,
    metadata jsonb not null default '{}'::jsonb
);

create table if not exists public.chunks (
    id uuid primary key default gen_random_uuid(),
    document_id uuid not null references public.documents(id) on delete cascade,
    content text not null,
    embedding vector(768) not null,
    chunk_index integer not null default 0,
    filename text not null,
    file_type text not null,
    uploaded_at timestamptz not null default now(),
    workspace_id text not null default 'team',
    telegram_user_id bigint not null,
    document_key text,
    version integer not null default 1,
    is_active boolean not null default true,
    content_hash text,
    metadata jsonb not null default '{}'::jsonb
);

create table if not exists public.conversations (
    dialog_id uuid primary key default gen_random_uuid(),
    telegram_user_id bigint not null,
    title text not null default 'Новый вопрос',
    summary text not null default '',
    is_active boolean not null default false,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    messages jsonb not null default '[]'::jsonb
);

create table if not exists public.messages (
    id uuid primary key default gen_random_uuid(),
    dialog_id uuid not null references public.conversations(dialog_id) on delete cascade,
    telegram_user_id bigint not null,
    role text not null check (role in ('user', 'assistant', 'system')),
    content text not null,
    attachments jsonb not null default '[]'::jsonb,
    created_at timestamptz not null default now()
);

create table if not exists public.bot_users (
    id uuid primary key default gen_random_uuid(),
    telegram_user_id bigint not null unique,
    role text not null default 'user' check (role in ('owner', 'admin', 'user')),
    is_active boolean not null default true,
    added_by bigint,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    metadata jsonb not null default '{}'::jsonb
);

create index if not exists documents_user_uploaded_at_idx
    on public.documents (telegram_user_id, uploaded_at desc);

create index if not exists documents_workspace_uploaded_at_idx
    on public.documents (workspace_id, uploaded_at desc);

create index if not exists chunks_user_uploaded_at_idx
    on public.chunks (telegram_user_id, uploaded_at desc);

create index if not exists chunks_workspace_uploaded_at_idx
    on public.chunks (workspace_id, uploaded_at desc);

create index if not exists chunks_document_id_idx
    on public.chunks (document_id);

create index if not exists chunks_embedding_idx
    on public.chunks using ivfflat (embedding vector_cosine_ops)
    with (lists = 100);

create index if not exists chunks_content_fts_idx
    on public.chunks using gin (to_tsvector('simple', content));

create index if not exists chunks_content_fts_ru_idx
    on public.chunks using gin (to_tsvector('russian', content));

create index if not exists chunks_content_trgm_idx
    on public.chunks using gin (content gin_trgm_ops);

create index if not exists chunks_filename_trgm_idx
    on public.chunks using gin (filename gin_trgm_ops);

create index if not exists chunks_document_key_trgm_idx
    on public.chunks using gin (document_key gin_trgm_ops);

create index if not exists chunks_heading_trgm_idx
    on public.chunks using gin ((metadata->>'chunk_heading') gin_trgm_ops);

create index if not exists documents_user_key_status_idx
    on public.documents (telegram_user_id, document_key, status, uploaded_at desc);

create index if not exists documents_workspace_key_status_idx
    on public.documents (workspace_id, document_key, status, uploaded_at desc);

create unique index if not exists documents_one_active_key_per_user_idx
    on public.documents (telegram_user_id, document_key)
    where status = 'active' and document_key is not null;

create unique index if not exists documents_one_active_key_per_workspace_idx
    on public.documents (workspace_id, document_key)
    where status = 'active' and document_key is not null;

create index if not exists documents_user_hash_status_idx
    on public.documents (telegram_user_id, content_hash, status)
    where content_hash is not null;

create index if not exists chunks_user_key_active_idx
    on public.chunks (telegram_user_id, document_key, is_active, uploaded_at desc);

create index if not exists chunks_workspace_key_active_idx
    on public.chunks (workspace_id, document_key, is_active, uploaded_at desc);

create unique index if not exists bot_users_telegram_user_id_idx
    on public.bot_users (telegram_user_id);

create index if not exists conversations_user_updated_at_idx
    on public.conversations (telegram_user_id, updated_at desc);

create unique index if not exists conversations_one_active_per_user_idx
    on public.conversations (telegram_user_id)
    where is_active;

create index if not exists messages_dialog_created_at_idx
    on public.messages (dialog_id, created_at desc);

create or replace function public.set_updated_at()
returns trigger
language plpgsql
set search_path = public
as $$
begin
    new.updated_at = now();
    return new;
end;
$$;

drop trigger if exists conversations_set_updated_at on public.conversations;
create trigger conversations_set_updated_at
before update on public.conversations
for each row execute function public.set_updated_at();

drop trigger if exists bot_users_set_updated_at on public.bot_users;
create trigger bot_users_set_updated_at
before update on public.bot_users
for each row execute function public.set_updated_at();

create or replace function public.touch_conversation_after_message()
returns trigger
language plpgsql
set search_path = public
as $$
begin
    update public.conversations
    set
        updated_at = now(),
        messages = messages || jsonb_build_array(
            jsonb_build_object(
                'id', new.id,
                'role', new.role,
                'content', new.content,
                'attachments', new.attachments,
                'created_at', new.created_at
            )
        )
    where dialog_id = new.dialog_id;
    return new;
end;
$$;

drop trigger if exists messages_touch_conversation on public.messages;
create trigger messages_touch_conversation
after insert on public.messages
for each row execute function public.touch_conversation_after_message();

create or replace function public.match_chunks(
    query_embedding vector(768),
    match_count integer default 6,
    match_threshold double precision default 0.25,
    p_workspace_id text default 'team',
    p_telegram_user_id bigint default null,
    p_course text default null
)
returns table (
    id uuid,
    document_id uuid,
    content text,
    filename text,
    file_type text,
    metadata jsonb,
    similarity double precision
)
language sql stable
set search_path = public
as $$
    select
        c.id,
        c.document_id,
        c.content,
        c.filename,
        c.file_type,
        c.metadata,
        1 - (c.embedding <=> query_embedding) as similarity
    from public.chunks c
    where
        c.is_active = true
        and (p_workspace_id is null or c.workspace_id = p_workspace_id)
        and (p_telegram_user_id is null or c.telegram_user_id = p_telegram_user_id)
        and (p_course is null or c.metadata->>'course' = p_course)
        and 1 - (c.embedding <=> query_embedding) >= match_threshold
    order by c.embedding <=> query_embedding
    limit match_count;
$$;

create or replace function public.match_chunks_hybrid(
    query_embedding vector(768),
    query_text text default null,
    vector_count integer default 20,
    keyword_count integer default 12,
    match_threshold double precision default 0.25,
    p_workspace_id text default 'team',
    p_telegram_user_id bigint default null,
    p_course text default null
)
returns table (
    id uuid,
    document_id uuid,
    content text,
    filename text,
    file_type text,
    chunk_index integer,
    metadata jsonb,
    similarity double precision,
    text_rank double precision,
    search_source text
)
language sql stable
set search_path = public
as $$
    with cleaned_query as (
        select nullif(trim(coalesce(query_text, '')), '') as q
    ),
    vector_matches as (
        select
            c.id,
            c.document_id,
            c.content,
            c.filename,
            c.file_type,
            c.chunk_index,
            c.metadata,
            1 - (c.embedding <=> query_embedding) as similarity,
            0::double precision as text_rank,
            'vector'::text as search_source
        from public.chunks c
        where
            c.is_active = true
            and (p_workspace_id is null or c.workspace_id = p_workspace_id)
            and (p_telegram_user_id is null or c.telegram_user_id = p_telegram_user_id)
            and (p_course is null or c.metadata->>'course' = p_course)
            and 1 - (c.embedding <=> query_embedding) >= match_threshold
        order by c.embedding <=> query_embedding
        limit vector_count
    ),
    keyword_matches as (
        select
            c.id,
            c.document_id,
            c.content,
            c.filename,
            c.file_type,
            c.chunk_index,
            c.metadata,
            1 - (c.embedding <=> query_embedding) as similarity,
            greatest(
                ts_rank_cd(
                    to_tsvector(
                        'simple',
                        concat_ws(' ', c.filename, c.document_key, c.metadata->>'course', c.metadata->>'chunk_heading', c.content)
                    ),
                    websearch_to_tsquery('simple', left(cq.q, 2000))
                ),
                ts_rank_cd(
                    to_tsvector(
                        'russian',
                        concat_ws(' ', c.filename, c.document_key, c.metadata->>'course', c.metadata->>'chunk_heading', c.content)
                    ),
                    websearch_to_tsquery('russian', left(cq.q, 2000))
                )
            )::double precision as text_rank,
            'keyword'::text as search_source
        from public.chunks c
        cross join cleaned_query cq
        where
            c.is_active = true
            and cq.q is not null
            and (p_workspace_id is null or c.workspace_id = p_workspace_id)
            and (p_telegram_user_id is null or c.telegram_user_id = p_telegram_user_id)
            and (p_course is null or c.metadata->>'course' = p_course)
            and (
                to_tsvector(
                    'simple',
                    concat_ws(' ', c.filename, c.document_key, c.metadata->>'course', c.metadata->>'chunk_heading', c.content)
                ) @@ websearch_to_tsquery('simple', left(cq.q, 2000))
                or to_tsvector(
                    'russian',
                    concat_ws(' ', c.filename, c.document_key, c.metadata->>'course', c.metadata->>'chunk_heading', c.content)
                ) @@ websearch_to_tsquery('russian', left(cq.q, 2000))
                or c.content ilike ('%' || left(cq.q, 160) || '%')
                or c.filename ilike ('%' || left(cq.q, 160) || '%')
                or c.document_key ilike ('%' || left(cq.q, 160) || '%')
                or c.metadata->>'course' ilike ('%' || left(cq.q, 160) || '%')
                or c.metadata->>'chunk_heading' ilike ('%' || left(cq.q, 160) || '%')
            )
        order by text_rank desc, c.embedding <=> query_embedding
        limit keyword_count
    ),
    combined as (
        select * from vector_matches
        union all
        select * from keyword_matches
    ),
    deduped as (
        select distinct on (id)
            id,
            document_id,
            content,
            filename,
            file_type,
            chunk_index,
            metadata,
            similarity,
            text_rank,
            search_source
        from combined
        order by id, (similarity * 0.75 + least(text_rank, 1.0) * 0.25) desc
    )
    select
        id,
        document_id,
        content,
        filename,
        file_type,
        chunk_index,
        coalesce(metadata, '{}'::jsonb) as metadata,
        similarity,
        text_rank,
        search_source
    from deduped
    order by (similarity * 0.75 + least(text_rank, 1.0) * 0.25) desc
    limit greatest(vector_count, keyword_count);
$$;

alter table public.documents enable row level security;
alter table public.chunks enable row level security;
alter table public.conversations enable row level security;
alter table public.messages enable row level security;
alter table public.bot_users enable row level security;
