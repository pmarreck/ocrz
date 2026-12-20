module Reader exposing (Effect(..), Model, Msg(..), Phase(..), Preview, Sample(..), Source(..), init, key, reply, title, update)

import Json.Decode as D exposing (Decoder)


type Sample
    = Miranda
    | Brown
    | Ticket
    | Faded
    | Small


type Source
    = Example Sample
    | Upload


key : Source -> String
key source =
    case source of
        Example Miranda ->
            "miranda"

        Example Brown ->
            "brown"

        Example Ticket ->
            "ticket"

        Example Faded ->
            "faded"

        Example Small ->
            "small"

        Upload ->
            "upload"


title : Sample -> String
title sample =
    case sample of
        Miranda ->
            "Miranda v. Arizona"

        Brown ->
            "Brown v. Board"

        Ticket ->
            "Rail ticket"

        Faded ->
            "Faded"

        Small ->
            "Low resolution"


type alias Preview =
    { name : String, image : String, pages : Int }


type Phase
    = Loading
    | Reading Preview
    | Finished Preview String
    | Stopped
    | Failed String


type alias Model =
    { id : Int
    , source : Source
    , page : Int
    , previous : Maybe String
    , line : Bool
    , zoom : Int
    , phase : Phase
    , copied : String
    }


type Msg
    = Choose Source
    | Go Int
    | ReadAll
    | Mode Bool
    | Stop
    | Zoom Int
    | Export Bool
    | Previewed Int Preview
    | Recognized Int String
    | Problem Int String
    | Clipboard Int Bool
    | Invalid


type Effect
    = None
    | Open Bool
    | Cancel
    | Save Bool String


init : Model
init =
    { id = 0, source = Example Miranda, page = 1, previous = Nothing, line = False, zoom = 100, phase = Loading, copied = "" }


valid : (a -> Bool) -> Decoder a -> Decoder a
valid condition decoder =
    decoder
        |> D.andThen
            (\value ->
                if condition value then
                    D.succeed value

                else
                    D.fail "Invalid reply"
            )


payload : String -> Decoder Msg
payload kind =
    let
        number : Decoder Int
        number =
            D.field "id" D.int
    in
    case kind of
        "preview" ->
            D.map2 Previewed
                number
                (D.map3 Preview
                    (D.field "name" D.string)
                    (D.field "image" (valid (String.startsWith "data:image/png;base64,") D.string))
                    (D.field "pages" (valid (\count -> count > 0 && count <= 10000) D.int))
                )

        "text" ->
            D.map2 Recognized number (D.field "text" D.string)

        "error" ->
            D.map2 Problem number (D.field "message" D.string)

        "clipboard" ->
            D.map2 Clipboard number (D.field "ok" D.bool)

        _ ->
            D.fail "Unknown reply"


reply : D.Value -> Msg
reply value =
    D.decodeValue (D.field "kind" D.string |> D.andThen payload) value |> Result.withDefault Invalid


begin : Bool -> Model -> ( Model, Effect )
begin fresh model =
    ( { model | id = model.id + 1, phase = Loading, copied = "" }, Open fresh )


complete : Preview -> String -> Model -> ( Model, Effect )
complete view result model =
    case model.previous of
        Nothing ->
            ( { model | phase = Finished view result }, None )

        Just previous ->
            let
                combined : String
                combined =
                    previous
                        ++ "Page "
                        ++ String.fromInt model.page
                        ++ "\n\n"
                        ++ (if String.isEmpty result then
                                "[No text detected]"

                            else
                                result
                           )
            in
            if model.page < view.pages then
                begin False { model | page = model.page + 1, previous = Just (combined ++ "\n\n") }

            else
                ( { model | phase = Finished view combined }, None )


update : Msg -> Model -> ( Model, Effect )
update msg model =
    let
        unchanged : ( Model, Effect )
        unchanged =
            ( model, None )
    in
    case msg of
        Choose source ->
            begin True { init | id = model.id, source = source, line = isTicket source }

        Go page ->
            if page >= 1 && page <= 10000 then
                begin False { model | page = page, previous = Nothing }

            else
                unchanged

        Mode line ->
            begin False { model | line = line, previous = Nothing }

        ReadAll ->
            case model.phase of
                Finished view _ ->
                    if view.pages > 1 && view.pages <= 12 && not model.line then
                        begin False { model | page = 1, previous = Just "" }

                    else
                        unchanged

                _ ->
                    unchanged

        Stop ->
            ( { model | id = model.id + 1, phase = Stopped, previous = Nothing }, Cancel )

        Zoom amount ->
            ( { model | zoom = clamp 60 240 (model.zoom + amount) }, None )

        Export copy ->
            case model.phase of
                Finished _ result ->
                    if String.isEmpty result then
                        unchanged

                    else
                        ( model, Save copy result )

                _ ->
                    unchanged

        Previewed id preview ->
            if model.id == id && model.phase == Loading then
                if model.page <= preview.pages then
                    ( { model | phase = Reading preview }, None )

                else
                    update Invalid model

            else
                unchanged

        Recognized id result ->
            case model.phase of
                Reading preview ->
                    if model.id == id then
                        complete preview result model

                    else
                        unchanged

                _ ->
                    unchanged

        Problem id message ->
            if model.id == id then
                ( { model | phase = Failed message, previous = Nothing }, Cancel )

            else
                unchanged

        Invalid ->
            ( { model | id = model.id + 1, phase = Failed "Invalid response from the document reader.", previous = Nothing }, Cancel )

        Clipboard id ok ->
            if model.id == id then
                ( { model
                    | copied =
                        if ok then
                            "Copied"

                        else
                            "Select the text to copy it manually."
                  }
                , None
                )

            else
                unchanged


isTicket : Source -> Bool
isTicket source =
    case source of
        Example Ticket ->
            True

        Example Faded ->
            True

        Example Small ->
            True

        _ ->
            False
