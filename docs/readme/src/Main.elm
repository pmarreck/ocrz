port module Main exposing (Action, State, main)

import Browser
import Html exposing (Html, a, button, div, h2, img, input, label, p, span, text)
import Html.Attributes as A
import Html.Events as Events
import Json.Decode as D
import Json.Encode as E
import Reader exposing (Effect(..), Model, Msg(..), Phase(..), Preview, Sample(..), Source(..))


port request : E.Value -> Cmd msg


port response : (D.Value -> msg) -> Sub msg


type alias State =
    { reader : Model, truth : String }


type Action
    = Act Msg
    | Navigate String
    | Drag


samples : List Sample
samples =
    [ Miranda, Brown, Ticket, Faded, Small ]


route : String -> Sample
route hash =
    List.filter (\sample -> hash == "#" ++ Reader.key (Example sample)) samples
        |> List.head
        |> Maybe.withDefault Miranda


receive : D.Value -> Action
receive value =
    case D.decodeValue (D.field "route" D.string) value of
        Ok hash ->
            if List.any (\sample -> hash == "#" ++ Reader.key (Example sample)) samples || hash == "" then
                Navigate hash

            else
                Drag

        Err _ ->
            Act (Reader.reply value)


main : Program D.Value State Action
main =
    Browser.element
        { init = init, update = update, subscriptions = \_ -> response receive, view = view }


init : D.Value -> ( State, Cmd Action )
init flags =
    case D.decodeValue (D.map2 Tuple.pair (D.field "truth" D.string) (D.field "hash" D.string)) flags of
        Ok ( truth, hash ) ->
            update (Navigate hash) { reader = Reader.init, truth = truth }

        Err _ ->
            update (Act Invalid) { reader = Reader.init, truth = "" }


update : Action -> State -> ( State, Cmd Action )
update action state =
    case action of
        Drag ->
            ( state, Cmd.none )

        Navigate hash ->
            update (Act (Choose (Example (route hash)))) state

        Act message ->
            let
                ( model, effect ) =
                    Reader.update message state.reader
            in
            ( { state | reader = model }, perform model effect )


perform : Model -> Effect -> Cmd Action
perform model effect =
    let
        send : String -> List ( String, E.Value ) -> Cmd Action
        send kind fields =
            request (E.object (( "kind", E.string kind ) :: ( "id", E.int model.id ) :: fields))
    in
    case effect of
        None ->
            Cmd.none

        Cancel ->
            send "cancel" []

        Save copy content ->
            send
                (if copy then
                    "copy"

                 else
                    "download"
                )
                [ ( "text", E.string content ) ]

        Open fresh ->
            send "open"
                [ ( "source", E.string (Reader.key model.source) )
                , ( "fresh", E.bool fresh )
                , ( "page", E.int model.page )
                , ( "line", E.bool model.line )
                ]


control : String -> String -> Msg -> Bool -> Html Action
control name caption msg enabled =
    button [ A.id name, A.type_ "button", A.disabled (not enabled), Events.onClick (Act msg) ] [ text caption ]


choice : Model -> Sample -> Html Action
choice model sample =
    let
        source : Source
        source =
            Example sample

        selected : Bool
        selected =
            model.source == source
    in
    a
        [ A.href ("#" ++ Reader.key source)
        , A.classList [ ( "chosen", selected ) ]
        , A.attribute "aria-current"
            (if selected then
                "true"

             else
                "false"
            )
        ]
        [ text (Reader.title sample) ]


picker : Model -> Html Action
picker model =
    div [ A.class "toolbar" ]
        [ div [ A.class "choices" ]
            [ span [ A.class "small" ] [ text "Try a sample" ]
            , choice model Miranda
            , choice model Brown
            , choice model Ticket
            ]
        , label [ A.class "pick" ]
            [ input
                [ A.type_ "file"
                , A.id "file"
                , A.accept ".pdf,.png,.jpg,.jpeg,application/pdf,image/png,image/jpeg"
                , Events.on "change" (D.succeed (Act (Choose Upload)))
                ]
                []
            , span [ A.class "upload-icon", A.attribute "aria-hidden" "true" ] []
            , text "Choose a file"
            ]
        , control "reset" "Reset" (Choose (Example Miranda)) True
        ]


viewer : Model -> Preview -> Html Action
viewer model preview =
    let
        ticket : Bool
        ticket =
            List.member model.source [ Example Ticket, Example Faded, Example Small ]

        sourceImage : Html Action
        sourceImage =
            img [ A.id "sample", A.src preview.image, A.alt preview.name, A.style "width" (String.fromInt model.zoom ++ "%") ] []
    in
    div [ A.class "scan" ]
        [ div [ A.class "panel-top" ]
            [ h2 [] [ text preview.name ]
            , div [ A.class "tools" ]
                [ control "smaller" "−" (Zoom -20) (model.zoom > 60)
                , span [] [ text (String.fromInt model.zoom ++ "%") ]
                , control "larger" "+" (Zoom 20) (model.zoom < 240)
                ]
            ]
        , if ticket then
            div [ A.class "qualities" ]
                [ a [ A.href "#ticket", A.classList [ ( "chosen", model.source == Example Ticket ) ] ] [ text "Original" ]
                , choice model Faded
                , choice model Small
                ]

          else
            text ""
        , div [ A.classList [ ( "paper", True ), ( "ticket", ticket ) ], A.tabindex 0, A.attribute "aria-label" "Scanned image" ]
            [ if ticket then
                div [ A.class "stub" ]
                    [ span [ A.class "small" ] [ text "NIGHT RAIL   /   Nº 0426" ]
                    , h2 [] [ text "Ashford   →   Bellhaven" ]
                    , sourceImage
                    , span [ A.class "small" ] [ text "ONE WAY   •   COACH 03" ]
                    ]

              else
                sourceImage
            ]
        , div [ A.class "pagebar" ]
            [ control "previous" "← Previous" (Go (model.page - 1)) (model.page > 1)
            , span [] [ text ("Page " ++ String.fromInt model.page ++ " of " ++ String.fromInt preview.pages) ]
            , control "next" "Next →" (Go (model.page + 1)) (model.page < preview.pages)
            ]
        ]


result : State -> Preview -> String -> List (Html Action)
result state preview content =
    let
        model : Model
        model =
            state.reader

        available : Bool
        available =
            not (String.isEmpty content)

        status : String
        status =
            if List.member model.source [ Example Ticket, Example Faded, Example Small ] then
                if state.truth == content then
                    "Exact match"

                else
                    "Different from the original"

            else if model.previous /= Nothing then
                "All " ++ String.fromInt preview.pages ++ " pages"

            else
                String.fromInt (List.length (String.words content)) ++ " words"
    in
    [ div [ A.class "panel-top" ]
        [ h2 [] [ text "Transcription" ]
        , div [ A.class "tools" ]
            [ control "copy" "Copy" (Export True) available
            , control "download" "Save .txt" (Export False) available
            ]
        ]
    , div [ A.class "transcript", A.tabindex 0, A.attribute "aria-label" "Recognized text" ]
        [ if available then
            Html.pre [ A.id "reading" ] [ text content ]

          else
            p [ A.id "reading" ] [ text "No text detected. Try a sharper scan or switch to single line for a cropped sentence." ]
        , if List.member model.source [ Example Ticket, Example Faded, Example Small ] then
            p [ A.class "truth" ] [ text ("Original text · " ++ state.truth) ]

          else
            text ""
        ]
    , div [ A.class "summary", A.id "status", A.attribute "role" "status" ]
        [ span [ A.class "dot" ] [], text status, text " · WebAssembly", span [] [ text model.copied ] ]
    ]


progress : String -> Html Action
progress message =
    div [ A.class "waiting", A.attribute "role" "status" ]
        [ span [ A.class "spinner" ] [], text message ]


panels : State -> List (Html Action)
panels state =
    let
        model : Model
        model =
            state.reader

        notice : String -> String -> List (Html Action)
        notice heading message =
            [ div [ A.class "notice", A.attribute "role" "alert" ] [ h2 [] [ text heading ], p [] [ text message ] ] ]

        pair : Preview -> List (Html Action) -> List (Html Action)
        pair preview right =
            [ viewer model preview, div [ A.class "output" ] right ]
    in
    case model.phase of
        Loading ->
            [ progress "Preparing the scan…" ]

        Reading preview ->
            pair preview [ progress ("Recognizing page " ++ String.fromInt model.page ++ " of " ++ String.fromInt preview.pages ++ "…") ]

        Finished preview content ->
            pair preview (result state preview content)

        Stopped ->
            notice "Recognition canceled" "Run OCR to start again, or choose another document."

        Failed message ->
            notice "Couldn’t read this document" (message ++ " Choose another file or reset the demo.")


actions : Model -> Html Action
actions model =
    let
        busy : Bool
        busy =
            case model.phase of
                Loading ->
                    True

                Reading _ ->
                    True

                _ ->
                    False

        multi : Html Action
        multi =
            case model.phase of
                Finished preview _ ->
                    if preview.pages > 12 then
                        text "For longer PDFs, read one page at a time."

                    else if preview.pages > 1 then
                        control "all" "Read all pages" ReadAll (not model.line)

                    else
                        text ""

                _ ->
                    text ""
    in
    div [ A.class "actions" ]
        [ div [ A.class "modes" ]
            [ button
                [ A.type_ "button"
                , A.id "page"
                , A.attribute "aria-pressed"
                    (if model.line then
                        "false"

                     else
                        "true"
                    )
                , Events.onClick (Act (Mode False))
                ]
                [ text "Full page" ]
            , button
                [ A.type_ "button"
                , A.id "line"
                , A.attribute "aria-pressed"
                    (if model.line then
                        "true"

                     else
                        "false"
                    )
                , Events.onClick (Act (Mode True))
                ]
                [ text "Single line" ]
            ]
        , span [ A.class "grow" ]
            [ text
                (if model.line then
                    "Use a crop with just one line of text."

                 else
                    "Find lines and columns in reading order."
                )
            ]
        , multi
        , if busy then
            control "cancel" "Cancel" Stop True

          else
            control "run" "Run OCR" (Go model.page) True
        ]


view : State -> Html Action
view state =
    div
        [ A.id "workspace"
        , Events.preventDefaultOn "dragover" (D.succeed ( Drag, True ))
        , Events.preventDefaultOn "drop" (D.succeed ( Act (Choose Upload), True ))
        ]
        [ picker state.reader
        , div [ A.class "hint" ]
            [ text "Drop a PDF, PNG or JPEG here · 20 MB max · up to 12 pages per batch"
            , span [] [ text "Files stay in this tab" ]
            ]
        , div [ A.class "panels" ] (panels state)
        , actions state.reader
        ]
